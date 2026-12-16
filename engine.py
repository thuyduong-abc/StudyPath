"""Shared inference engine. Notebook and Streamlit use exactly these functions.
All data-derived settings are learned from the training set and exported in a bundle.
"""
from itertools import combinations
from threading import RLock
import numpy as np
import pandas as pd
import shap

MAX_CHANGE_SD = 1.5
N_STAGES = 3
CONT_STEP = 0.1
PRIORITY_WEIGHT = {"Actionable": 1.0, "Partially Actionable": 0.5, "Non-actionable": 0.0}
MIN_SHAP_SHARE = 0.05
DIR_SIGN = {"Increase": 1, "Decrease": -1}
# Conservative illustrative caps per plan, NOT clinical recommendations or empirically validated limits.
DIRECT_CAP = {"study_hours_per_day": 1.0, "sleep_hours": 1.0, "phone_usage_hours": 1.0}
DIRECT_DIRECTION = {"study_hours_per_day": "Increase", "sleep_hours": "Increase", "phone_usage_hours": "Decrease"}
ACTION_HINT = {
    "study_hours_per_day": "Lập lịch học phù hợp, chia phiên học và nghỉ giải lao.",
    "sleep_hours": "Điều chỉnh lịch ngủ nếu đang thiếu ngủ; không xem đích mô hình là mức ngủ lý tưởng.",
    "phone_usage_hours": "Giảm sử dụng không thiết yếu, đặt giới hạn ứng dụng.",
    "focus_score": "Giảm xao nhãng, thử học theo phiên ngắn; chỉ là mục tiêu gián tiếp.",
    "stress_level": "Chia nhỏ công việc, nghỉ ngơi và tìm hỗ trợ khi cần; không đặt mức giảm bắt buộc.",
    "attendance_percentage": "Lên kế hoạch dự các buổi học còn lại; không thay đổi tỷ lệ đã ghi nhận.",
    "final_grade": "Mục tiêu học tập dài hạn, không chỉnh trực tiếp điểm đã có.",
}
_lock = RLock()

def configure(bundle):
    global final_pipeline, score_pipeline, output_classes, raw_cols, gender_cats, train_mean, sd_of, cand_df, actionability_map, integer_features, level_explainer, input_bounds, model_name, bundle_mode
    final_pipeline = bundle["model"]
    score_pipeline = bundle["probability_model"]
    output_classes = list(bundle["classes"])
    raw_cols = list(bundle["features"])
    gender_cats = list(bundle["gender_categories"])
    train_mean = bundle["train_mean"]
    sd_of = bundle["train_sd"]
    cand_df = bundle["candidates"].set_index("Factor")
    actionability_map = bundle["actionability"]
    integer_features = set(bundle["integer_features"])
    input_bounds = bundle["input_bounds"]
    model_name = bundle["model_name"]
    bundle_mode = bundle.get("mode", "full")
    level_explainer = shap.Explainer(_level_fn, encode_raw(bundle["background"]), algorithm="permutation", seed=42)

def class_names_of(model):
    return [output_classes[int(c)] if isinstance(c, (int, np.integer)) else str(c) for c in model.classes_]

def model_class(x_raw):
    return np.array([output_classes[int(v)] if isinstance(v, (int, np.integer)) else str(v) for v in final_pipeline.predict(x_raw[raw_cols])])

def level_from_raw(x_raw):
    order = [class_names_of(score_pipeline).index(c) for c in output_classes]
    return np.asarray(score_pipeline.predict_proba(x_raw[raw_cols]))[:, order] @ np.arange(len(output_classes))

def encode_raw(x_raw):
    d = x_raw[raw_cols].copy()
    d["gender"] = d["gender"].map(dict(zip(gender_cats, range(len(gender_cats)))))
    return d.astype(float)

def _level_fn(A):
    d = pd.DataFrame(np.asarray(A, dtype=float), columns=raw_cols)
    d["gender"] = d["gender"].round().astype(int).map(dict(enumerate(gender_cats)))
    return level_from_raw(d)

def local_level_shap(x_raw, max_evals=1000):
    with _lock:
        # Serialize access to the shared permutation explainer.
        np.random.seed(42)
        e = level_explainer(encode_raw(x_raw), max_evals=max_evals, silent=True)
    return pd.Series(np.asarray(e.values)[0], index=raw_cols), float(np.ravel(e.base_values)[0])

def validate_input(data):
    if set(data) != set(raw_cols):
        raise ValueError("Cần đủ đúng 16 predictors; không nhập ID hoặc productivity_score.")
    clean = {}
    for f in raw_cols:
        if f == "gender":
            if data[f] not in gender_cats: raise ValueError("Gender không thuộc các nhóm đã học.")
            clean[f] = data[f]
        else:
            v = float(data[f]); lo, hi = input_bounds[f]
            if not np.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{f}: cần nằm trong miền training [{lo}, {hi}].")
            if f in integer_features and not v.is_integer(): raise ValueError(f"{f}: cần số nguyên.")
            clean[f] = int(v) if f in integer_features else v
    if clean["study_hours_per_day"] + clean["sleep_hours"] > 24:
        raise ValueError("Tổng thời gian học và ngủ không được vượt 24 giờ.")
    return pd.DataFrame([clean], columns=raw_cols)

def priority_factors(x_raw, local_shap, pathway_needed=True):
    """Bảng cho TẤT CẢ 16 biến: biến nào được xếp Priority, biến nào bị loại và vì sao."""
    rows = []
    total_abs = float(local_shap.abs().sum())
    for f in raw_cols:
        shap_v = float(local_shap[f]); cur = x_raw[f].iloc[0]
        base = {"Factor": f, "Current": cur, "Local_SHAP": shap_v,
                "Actionability": actionability_map.get(f, "-"), "Direction": "-", "Lower": np.nan, "Upper": np.nan,
                "Room": np.nan, "Weight": 0.0, "Score": 0.0, "Direction_Check": "-"}
        if f not in cand_df.index:
            why = ("không can thiệp được" if actionability_map.get(f) == "Non-actionable"
                   else "chưa đủ bằng chứng ủng hộ")
            rows.append({**base, "Status": f"Loại: {why}"}); continue
        r = cand_df.loc[f]; d = DIR_SIGN[r["Evidence_Based_Direction"]]; cur = float(cur)
        lo, hi = float(r["Feasible_Lower"]), float(r["Feasible_Upper"])
        room = (hi - cur) if d > 0 else (cur - lo)               # còn đi được bao nhiêu theo hướng có lợi
        w = PRIORITY_WEIGHT[r["Actionability"]]
        if not pathway_needed:
            status = "Giữ vững (đã ở lớp cao nhất)"
        elif shap_v >= 0:
            status = "Không ưu tiên: đang đẩy lên (SHAP >= 0)"
        elif abs(shap_v) < MIN_SHAP_SHARE * total_abs:
            status = f"Không ưu tiên: ảnh hưởng quá nhỏ (< {MIN_SHAP_SHARE:.0%} tổng |SHAP|)"
        elif room <= 1e-9:
            status = "Không ưu tiên: hết dư địa trong khoảng khả thi"
        else:
            status = "Ứng viên"
        # kiểm tra: SHAP âm thường nghĩa là giá trị đang ở phía bất lợi so với trung bình
        if shap_v < 0:
            unfav = (cur < train_mean[f]) if d > 0 else (cur > train_mean[f])
            check = "khớp" if unfav else "lệch (xem lại)"
        else:
            check = "-"
        rows.append({**base, "Current": cur, "Direction": r["Evidence_Based_Direction"], "Lower": lo, "Upper": hi,
                     "Room": room, "Weight": w, "Score": (-shap_v * w) if status == "Ứng viên" else 0.0,
                     "Direction_Check": check, "Status": status})
    tbl = pd.DataFrame(rows)
    ranked = tbl[tbl["Score"] > 0].sort_values("Score", ascending=False)
    labels = {f: f"Priority {i + 1}" for i, f in enumerate(ranked["Factor"])}
    tbl["Priority"] = tbl["Factor"].map(labels).fillna("-")
    tbl["Status"] = np.where(tbl["Priority"] != "-", "Ưu tiên cải thiện", tbl["Status"].where(tbl["Status"] != "Ứng viên", "Không ưu tiên: điểm = 0"))
    tbl["_o"] = np.where(tbl["Priority"] != "-", 0, 1)
    tbl["_p"] = tbl["Priority"].str.extract(r"(\d+)")[0].astype(float)
    tbl = tbl.sort_values(["_o", "_p", "Local_SHAP"], ascending=[True, True, True]).drop(columns=["_o", "_p"]).reset_index(drop=True)
    return tbl
 


def cf_inputs(pri, limits=None):
    """Only three directly controllable habits enter the recommended plan.
    Other priority factors stay visible as indirect goals, not direct interventions.
    """
    limits = limits or {}
    t = pri[pri['Factor'].isin(DIRECT_CAP)].copy().reset_index(drop=True)
    if t.empty:
        return t
    t = t[t.apply(lambda r: r['Direction'] == DIRECT_DIRECTION[r['Factor']], axis=1)].copy()
    t['d'] = t['Direction'].map(DIR_SIGN).astype(int)
    t['Cap'] = [min(MAX_CHANGE_SD * float(sd_of[f]), DIRECT_CAP[f], max(0., float(limits.get(f, DIRECT_CAP[f])))) for f in t['Factor']]
    t['Room_eff'] = np.minimum(t['Room'].astype(float), t['Cap'])
    # Do not keep increasing an already long sleep duration solely to cross a model threshold.
    # 9 h is an illustrative upper bound of this prototype, not individual medical guidance.
    t['Room_eff'] = [min(room, max(0., 9.0 - cur)) if f == 'sleep_hours' else room for f,cur,room in zip(t['Factor'],t['Current'],t['Room_eff'])]
    t['Step'] = CONT_STEP
    return t[t['Room_eff'] >= CONT_STEP - 1e-9].reset_index(drop=True)

def _move(x_raw, t, fraction, drop=()):
    x = x_raw.copy()
    for r in t.itertuples():
        if r.Factor in drop: continue
        units = np.floor(fraction * r.Room_eff / r.Step + 1e-9) * r.Step
        x[r.Factor] = round(float(r.Current) + r.d * units, 6)
    return x

def _valid_time(x):
    return bool((x['study_hours_per_day'] + x['sleep_hours'] <= 24 + 1e-9).all())

def find_counterfactual(x_raw, t, target_i):
    """Try 5% increments of permitted changes for every non-empty subset (max 7).
    Batch prediction; choose least total standardized change among tested paths.
    No monotonicity assumption; no global optimality claim.
    """
    best = {'feasible': False, 'lam': 0., 'drop': (), 'x': x_raw.copy()}
    if t.empty: return best
    factors = list(t['Factor']); samples = []; meta = []
    for n in range(1, len(factors)+1):
        for kept in combinations(factors, n):
            drop = tuple(f for f in factors if f not in kept)
            for fraction in np.linspace(.05, 1., 20):
                x = _move(x_raw, t, fraction, drop)
                if not _valid_time(x): continue
                changes = [abs(float(x[f].iloc[0])-float(x_raw[f].iloc[0])) for f in factors]
                cost = sum(c / float(sd_of[f]) for f,c in zip(factors,changes))
                if cost <= 1e-9: continue
                samples.append(x); meta.append((float(fraction), drop, cost, sum(c>1e-9 for c in changes)))
    if not samples: return best
    preds = model_class(pd.concat(samples, ignore_index=True))
    ranks = np.array([output_classes.index(c) for c in preds])
    start_i = output_classes.index(model_class(x_raw)[0])
    best_i = int(np.argmax(ranks))
    if ranks[best_i] > start_i:
        best.update(x=samples[best_i], lam=meta[best_i][0], drop=meta[best_i][1])
    valid = sorted(np.flatnonzero(ranks >= target_i), key=lambda i:(meta[i][2],meta[i][3],-ranks[i]))
    for i in valid:
        fraction, drop, _, _ = meta[i]
        stages = [_move(x_raw,t,fraction*k/N_STAGES,drop) for k in range(1,N_STAGES+1)]
        if not all(_valid_time(x) for x in stages): continue
        stage_ranks = [start_i] + [output_classes.index(c) for c in model_class(pd.concat(stages,ignore_index=True))]
        if any(b < a for a,b in zip(stage_ranks, stage_ranks[1:])): continue
        return {'feasible': True, 'lam': fraction, 'drop': drop, 'x': samples[i]}
    return best

def build_pathway(x_raw, pri, cur_cls, limits=None):
    cur_i = output_classes.index(cur_cls); target_i = cur_i + 1
    out = {'cur_class':cur_cls,'target_class':output_classes[target_i] if target_i<len(output_classes) else None,
           'feasible':None,'plan':pd.DataFrame(),'stages':pd.DataFrame(),'new_class':cur_cls,
           'total_sd':0.,'n_plan':0,'drop':(),'reach_class':cur_cls,'p_before':np.nan,'p_after':np.nan,
           'stage_actions':pd.DataFrame(),'indirect_goals':pd.DataFrame(), 'status':'maintenance'}
    if len(pri):
        indirect = pri[~pri['Factor'].isin(DIRECT_CAP)][['Factor','Direction','Actionability']].copy()
        indirect['Suggested Action'] = indirect['Factor'].map(ACTION_HINT).fillna('Thảo luận phương án hỗ trợ phù hợp.')
        out['indirect_goals']=indirect
    if target_i>=len(output_classes): return out
    out['status']='no_plan'
    if pri.empty: return out
    t=cf_inputs(pri,limits); cf=find_counterfactual(x_raw,t,target_i)
    x_new=cf['x']; out.update(feasible=cf['feasible'],new_class=model_class(x_new)[0],drop=cf['drop'])
    out['reach_class']=out['new_class']
    if not cf['feasible']: return out
    plan=t[~t['Factor'].isin(cf['drop'])].copy()
    plan['Suggested']=[float(x_new[f].iloc[0]) for f in plan['Factor']]
    plan['Change']=plan['Suggested']-plan['Current'].astype(float)
    plan['Change_SD']=plan['Change'].abs()/sd_of[plan['Factor']].values
    plan['Chạm giới hạn']=np.where(np.isclose(plan['Change'].abs(),plan['Room_eff']),'có','')
    plan=plan[plan['Change'].abs()>1e-9].reset_index(drop=True)
    plan['Suggested Action']=plan['Factor'].map(ACTION_HINT)
    st={'Hiện tại':[float(x_raw[f].iloc[0]) for f in plan['Factor']]}; cls_row=[cur_cls]; actions=[]
    previous=x_raw
    for k in range(1,N_STAGES+1):
        xk=_move(x_raw,t,cf['lam']*k/N_STAGES,cf['drop'])
        st[f'Giai đoạn {k}']=[float(xk[f].iloc[0]) for f in plan['Factor']]; cls_row.append(model_class(xk)[0])
        for f in plan['Factor']:
            a,b=float(previous[f].iloc[0]),float(xk[f].iloc[0])
            if abs(b-a)>1e-9:
                actions.append({'Stage':k,'Factor':f,'From':a,'To':b,'Action':ACTION_HINT[f]})
        previous=xk
    stages=pd.DataFrame(st,index=plan['Factor']).round(6).astype(object); stages.loc['-> Lớp dự đoán']=cls_row
    ti=class_names_of(score_pipeline).index(out['target_class'])
    out.update(status='valid_scenario',plan=plan,stages=stages,stage_actions=pd.DataFrame(actions),n_plan=len(plan),total_sd=float(plan['Change_SD'].sum()),
               p_before=float(score_pipeline.predict_proba(x_raw)[0,ti]),p_after=float(score_pipeline.predict_proba(x_new)[0,ti]))
    return out

def make_x_new(x_raw,plan):
    x=x_raw.copy()
    for r in plan.itertuples(): x[r.Factor]=float(r.Suggested)
    return x

def check_constraints(x_raw,plan,tgt_cls):
    x_new=make_x_new(x_raw,plan)
    changed=[c for c in raw_cols if x_new[c].iloc[0]!=x_raw[c].iloc[0]]
    checks={
      'Only supported direct habits': all(f in cand_df.index and f in DIRECT_CAP for f in changed),
      'Evidence-based direction': all(np.sign(r.Change)==r.d and r.Direction==DIRECT_DIRECTION.get(r.Factor) for r in plan.itertuples()),
      'Directional training bounds': all((r.Suggested<=r.Upper+1e-9) if r.d>0 else (r.Suggested>=r.Lower-1e-9) for r in plan.itertuples()),
      'Change caps (SD + practical + user)': all(abs(r.Change)<=min(r.Cap,r.Room_eff)+1e-9 for r in plan.itertuples()),
      'Study + sleep <= 24h': _valid_time(x_new),
      'Sleep cap if changed': 'sleep_hours' not in changed or float(x_new['sleep_hours'].iloc[0])<=9+1e-9,
      'Model reaches target or higher': output_classes.index(model_class(x_new)[0])>=output_classes.index(tgt_cls)}
    return pd.DataFrame({'Ràng buộc':list(checks),'Kết quả':['Pass' if v else 'FAIL' for v in checks.values()]})

def analyze_student(data,limits=None,max_evals=300):
    x=validate_input(data); pred=model_class(x)[0]
    sv,base=local_level_shap(x,max_evals)
    table=priority_factors(x,sv,pathway_needed=pred!=output_classes[-1]); pri=table[table['Priority']!='-']
    pw=build_pathway(x,pri,pred,limits)
    audit=check_constraints(x,pw['plan'],pw['target_class']) if pw['feasible'] else pd.DataFrame()
    return {'prediction':pred,'expected_level':float(level_from_raw(x)[0]),'local_shap':sv,'base':base,'priority':pri,'priority_all':table,'pathway':pw,'audit':audit}
