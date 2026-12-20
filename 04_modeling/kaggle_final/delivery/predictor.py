"""API dự đoán theo số trường quan sát được."""

from functools import lru_cache
from engine import *


class Registry:
    def __init__(self):
        self.path = ROOT / "model_registry.json"
        self.info = {}

    def load(self):
        self.info = json.loads(self.path.read_text(encoding="utf8"))
        return self

    def save(self):
        self.path.write_text(
            json.dumps(self.info, ensure_ascii=False, indent=2),
            encoding="utf8",
        )


@lru_cache(maxsize=12)
def artifact(path):
    return joblib.load(ROOT / path)


def predict(user_input: dict, model_key="auto"):
    """Nhận diện tích dương và các trường tùy chọn, trả giá tỷ đồng."""
    info = Registry().load().info
    u = {k: v for k, v in user_input.items() if pd.notna(v) and v != ""}
    if A not in u or set(u) - set(
        [A, Q, B, *FIELDS, *GPS, "Địa chỉ", "Mô tả", "Tiêu đề"]
    ):
        raise ValueError("Kiểm tra tên trường và diện tích.")
    for k in [A, *FIELDS, *GPS]:
        if k in u:
            u[k] = float(u[k])
            if not np.isfinite(u[k]) or u[k] < 0 or (k == A and u[k] == 0):
                raise ValueError(k)
    for k in [Q, B]:
        if k in u and u[k] not in info["levels"][k]:
            raise ValueError(k)
    if len(set(GPS) & set(u)) == 1:
        raise ValueError("Nhập đủ cặp GPS")
    if GPS[0] in u and not (9 < u[GPS[0]] < 12 and 105 < u[GPS[1]] < 108):
        raise ValueError("GPS ngoài vùng")
    level = "area"
    if set(BASE) <= set(u):
        level = "basic"
    if level == "basic" and "so_phong_ngu" in u:
        level = "five"
    if {A, Q, B, *FIELDS} <= set(u):
        level = "extended"
    if set(GPS) <= set(u):
        level = "gps"
    k = info["routes"][level] if model_key == "auto" else model_key
    spec = info["models"][k]
    p, r = artifact("preprocessing.joblib")
    x = features(expand(pd.DataFrame([u]), r), p)[spec["fs"]]
    price = float(infer(artifact(spec["path"]), x)[0])
    q = info["limits"][k + "_" + level]
    return dict(
        price=price,
        lower=max(0, float(np.expm1(np.log1p(price) - q))),
        upper=float(np.expm1(np.log1p(price) + q)),
        model=k,
        level=level,
        imputed=sorted(set([A, Q, B, *FIELDS, *GPS]) - set(u)),
    )
