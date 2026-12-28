# 전역 레벨·타깃 열 설정 참조를 위한 설정 모듈 로드
# - C : 저장된 체크포인트와 현재 실행 환경의 일관성 검증
import config as C

# 배열 연산, 예측 비교, 정확도 집계를 위한 수치 계산 라이브러리 로드
# - np : 표준화 numpy 계산, 클래스 매핑, 정확도 평균 산출
import numpy as np

# 체크포인트 로드, 추론 제어, 텐서 비교·확률 변환용 파이토치 핵심 라이브러리 로드
# - torch : frozen.pt 안전 로드(weights_only=True), no_grad, equal/allclose, softmax 수행
import torch

# 5교시 잔차 MLP 모델 클래스 로드
# - Model : frozen.pt 가중치 복원 대상 기본 신경망 구조
from s05_model import Model

# 클래스별 오분류 분포 집계를 위한 혼동행렬 함수 로드
# - confusion_matrix : 시험 세트의 실제 vs 예측 교차표 생성
from sklearn.metrics import confusion_matrix

# 산출 폴더 경로 조회 및 CSV·JSON 결과 저장용 내부 유틸리티 로드
# - output : frozen.pt 위치 및 평가 산출물 저장 경로 반환
# - save_csv : test.csv, predictions.csv, residual_*.csv 기록
# - write_json : class_map.json, dry_bean.json, day30_manifest.json 기록
from utils.core import output, save_csv, write_json

# 분할 재현 및 Macro F1 계산용 내부 유틸리티 로드
# - macro : 클래스 불균형 대응 Macro F1 점수 산출
# - split_rows : 저장된 행 번호와 현재 분할의 일치 여부 대조
from utils.data_loader import macro, split_rows

# 원본 표 데이터 로드 및 무결성 해시 조회용 내부 유틸리티 로드
# - read_table : 특성 행렬, 정답 벡터, 컬럼·클래스, SHA-256 해시 반환
from utils.data_validator import read_table

# 8교시 최종 근거 문서 기록 및 혼동행렬 시각화 함수 로드
# - final_evidence : 실행근거.md에 복원·시험 요약 반영
# - heatmap : confusion_matrix.png 이미지 생성
from utils.evidence import final_evidence
from utils.visualization import heatmap

"""
동결된 체크포인트(frozen.pt)를 CPU에서 복원·검증한 뒤 시험 데이터를 최종 평가하는 모듈

기준 모델(로지스틱 회귀), 첫 신경망(Model), 사용자 설계 잔차 신경망(MyNet B)을 모두 CPU에서 재조립하고
저장된 검증 예측·로짓과의 일치를 통과한 경우에만 시험 세트를 단 한 번 채점.
혼동행렬·예측 상세·후속 연동용(dry_bean.json, day30_manifest.json) 해시 매니페스트까지 생성
"""


@torch.no_grad()
def evaluate():
    """frozen.pt 복원 검증 통과 후 ML·DNN·MyNet B의 시험 성능 및 연동 산출물을 생성"""
    file = output() / "frozen.pt"
    if not file.exists():
        raise SystemExit("같은 데이터와 RUN_NAME으로 7교시를 먼저 완료하세요.")

    # 임의 코드 실행 방지를 위해 weights_only=True로 CPU 안전 로드
    ck = torch.load(file, map_location="cpu", weights_only=True)
    d = read_table()

    # 원본 데이터 해시·열 순서·클래스·타깃이 학습 당시와 다르면 오평가 방지를 위해 중단
    if (
        ck["level"] != C.LEVEL
        or d.columns != ck["columns"]
        or d.classes != ck["classes"]
        or d.digest != ck["digest"]
        or C.TARGET_COLUMN != ck["target"]
    ):
        raise SystemExit(
            "모델과 원본 또는 열 순서가 다릅니다. 7교시 환경을 복원하세요."
        )

    # 저장된 검증·시험 행 번호와 현재 분할의 완전 일치 여부 확인
    _, val, test = split_rows(d)
    if val.tolist() != ck["val_ids"] or test.tolist() != ck["test_ids"]:
        raise SystemExit("저장한 행 번호와 분할이 다릅니다.")

    # 구조만 생성된 Model에 체크포인트 내부 state 딕셔너리만 정확히 주입 후 평가 모드 전환
    net = Model(len(d.columns), len(d.classes), ck["config"]["drop"])
    net.load_state_dict(ck["state"])
    net.eval()

    def standardized(ids):
        """저장된 훈련 기준 평균·표준편차로 지정 행의 입력 특성을 표준화해 반환"""
        return (d.X[ids] - ck["mean"].numpy()) / ck["std"].numpy()

    def infer(ids):
        """체크포인트의 scaled 설정에 맞춰 지정 행을 전처리하고 Model 로짓 반환"""
        raw = standardized(ids) if ck["config"]["scaled"] else d.X[ids]
        return net(torch.tensor(raw, dtype=torch.float32))

    # 검증 세트 예측 클래스와 저장 당시 로짓(원점수) 일치 여부로 복원 무결성 확인
    logits = infer(val)
    saved = ck["val_logits"]
    same = torch.equal(logits.argmax(1), saved.argmax(1))
    if not same or not torch.allclose(logits, saved, atol=1e-4, rtol=1e-4):
        raise SystemExit(
            "복원 검증 실패. 모델 코드, 저장 파일과 입력 기준을 확인하세요. 시험은 중단합니다."
        )
    print("reload OK", len(val), "점수 개수", logits.numel())

    # 7교시 사용자 설계 잔차 신경망(MyNet) 클래스 지연 로드
    # - MyNet : 체크포인트에 기록된 width로 B 경로 모델 재조립
    from s07_compare import MyNet

    if "project" not in ck:
        raise SystemExit(
            "v6 실험 결과가 필요합니다. 새 RUN_NAME으로 4교시부터 실행하세요."
        )

    # MyNet B 가중치 복원 및 전체 하위 계층(Dropout·BatchNorm) 평가 모드 강제 전환
    own = ck["project"]
    my_net = MyNet(len(d.columns), len(d.classes), own["width"], True)
    my_net.load_state_dict(own["state"])
    my_net.eval()
    if my_net.training or any(layer.training for layer in my_net.modules()):
        raise SystemExit(
            "B 모델 전체를 평가 모드로 바꿔 주세요. Dropout과 배치 정규화를 확인하세요."
        )

    def my_scores(ids):
        """표준화된 입력을 1024건 단위로 분할 추론해 MyNet B의 전체 로짓 결합 반환"""
        values = torch.tensor(standardized(ids), dtype=torch.float32)
        return torch.cat([my_net(batch) for batch in values.split(1024)])

    # B 모델도 시험 채점 진입 전에 저장된 검증 로짓과의 완전 일치 통과 필수
    again = my_scores(val)
    reference = own["val_logits"]
    if not torch.equal(again.argmax(1), reference.argmax(1)) or not torch.allclose(
        again, reference, atol=1e-4, rtol=1e-4
    ):
        raise SystemExit("직접 만든 B의 복원 검증 실패. 시험 채점을 중단합니다.")
    print("MyNet reload OK", len(val), "점수 개수", again.numel())

    # 두 모델의 복원 검증 통과 후 시험 데이터 추론 수행 (이전 모델 선택 결정 변경 금지)
    scores = infer(test)
    # 행별 클래스 점수(dim=1)를 합이 1인 품종 확률 분포로 변환
    probs = scores.softmax(dim=1)
    pred = probs.argmax(1).numpy()

    # 저장된 계수·절편으로 로지스틱 회귀(ML) 시험 예측 재현
    decision = standardized(test) @ ck["ml_w"].numpy().T + ck["ml_b"].numpy()
    # 이진 분류(1열)는 부호 기준, 다중 분류는 최대 점수 열 기준으로 클래스 선택
    ix = (
        (decision[:, 0] > 0).astype(int)
        if decision.shape[1] == 1
        else decision.argmax(axis=1)
    )
    base = np.asarray(ck["ml_class"])[ix]
    truth = d.y[test]

    # ML과 DNN 시험 성능 지표 집계 및 출력
    metrics = []
    for name, y_hat in [("ML", base), ("DNN", pred)]:
        row = dict(
            model=name,
            selected=ck["selected"] == name,
            n=len(test),
            correct=int((truth == y_hat).sum()),
            accuracy=float(np.mean(truth == y_hat)),
            macro_f1=macro(truth, y_hat, len(d.classes)),
        )
        metrics.append(row)
        print(
            name,
            "시험 정확도",
            f"{row['accuracy']:.2%}",
            "Macro F1",
            f"{row['macro_f1']:.4f}",
        )

    # 행별 실제값·ML 예측·DNN 예측·최대 확률 기록 및 혼동행렬 산출물 저장
    details = []
    for i, idx in enumerate(test):
        details.append(
            dict(
                row_id=int(idx),
                actual=d.classes[truth[i]],
                ML=d.classes[base[i]],
                DNN=d.classes[pred[i]],
                dnn_correct=bool(pred[i] == truth[i]),
                confidence=round(float(probs[i].max()), 6),
            )
        )
    cm = confusion_matrix(truth, pred, labels=np.arange(len(d.classes)))
    save_csv("test.csv", metrics)
    save_csv("predictions.csv", details)
    write_json("class_map.json", dict(labels=d.classes, confusion_matrix=cm.tolist()))
    heatmap(cm, d.classes)
    final_evidence(metrics, details, ck, logits.numel())

    # 실행근거.md 후미 추가 기록용 헬퍼 지연 로드
    # - write : MyNet B 독립 시험 결과 요약 문단 추가
    from utils.evidence import write

    # 두 모델 복원 검증이 끝난 뒤 MyNet B 시험 성능 및 혼동행렬 독립 평가
    my_probs = my_scores(test).softmax(dim=1)
    guesses = my_probs.argmax(1).numpy()
    hits = int((guesses == truth).sum())
    measure = dict(
        model="MyNet_B",
        width=own["width"],
        seed=own["seed"],
        n=len(test),
        correct=hits,
        accuracy=hits / len(test),
        macro_f1=macro(truth, guesses, len(d.classes)),
    )
    cases = [
        dict(
            row_id=int(idx),
            actual=d.classes[truth[j]],
            predicted=d.classes[guesses[j]],
            confidence=float(my_probs[j].max()),
            correct=bool(guesses[j] == truth[j]),
        )
        for j, idx in enumerate(test)
    ]
    matrix = confusion_matrix(truth, guesses, labels=np.arange(len(d.classes)))
    save_csv(
        "residual_confusion.csv",
        [
            dict(
                actual=label,
                **{"pred_" + name: int(value) for name, value in zip(d.classes, row)},
            )
            for label, row in zip(d.classes, matrix)
        ],
    )
    save_csv("residual_test.csv", [measure])
    save_csv("residual_predictions.csv", cases)

    # 오답이 있으면 가장 과신한 사례를, 없으면 확신이 가장 낮았던 정답을 오류 분석 대표 사례로 선택
    wrong = [case for case in cases if not case["correct"]]
    example = (
        max(wrong, key=lambda v: v["confidence"])
        if wrong
        else min(cases, key=lambda v: v["confidence"])
    )
    title = "높은 확률을 준 오답" if wrong else "오답 없음 · 확률이 가장 낮은 정답"
    print(
        f"직접 만든 B | 정답 {hits}/{len(test)} | 정확도 {measure['accuracy']:.2%} | Macro F1 {measure['macro_f1']:.4f}"
    )
    print(title, example)
    write(
        f"\n### 내가 만든 잔차 신경망 B · 너비 {own['width']}\n\n"
        f"복원 {len(val):,}건 · {again.numel():,}개 점수 일치(허용오차 적용)\n\n"
        f"시험 정답 {hits}/{len(test)} · 정확도 {measure['accuracy']:.2%} · Macro F1 {measure['macro_f1']:.4f}\n\n"
        f"{title} · row_id {example['row_id']} · 실제 {example['actual']} → "
        f"예측 {example['predicted']} · 확률 {example['confidence']:.2%}\n",
        "a",
    )

    # 후속 수업(12/30) 연동 통신 테스트용 샘플 JSON 및 SHA-256 매니페스트 생성
    if file.parents[1].name == "dry_bean":
        # 인계 파일 무결성 해시 생성용 표준 라이브러리 지연 로드
        # - hashlib : frozen.pt와 dry_bean.json의 SHA-256 다이제스트 계산
        import hashlib

        # 시험 데이터 오염 방지를 위해 이미 훈련에 쓰인 첫 행만 샘플 입력으로 사용
        train_ids, _, _ = split_rows(d)
        i = int(train_ids[0])
        write_json("dry_bean.json", dict(zip(d.columns, d.X[i].tolist())))
        write_json(
            "day30_manifest.json",
            dict(
                purpose="classroom",
                training_approved=False,
                level=C.LEVEL,
                selected=ck["selected"],
                columns=d.columns,
                classes=d.classes,
                dataset_sha256=d.digest,
                train_row_id=i,
                files={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (file, output() / "dry_bean.json")
                },
            ),
        )
        print(
            "12/30 연동용 frozen.pt와 dry_bean.json · 해시 확인은 day30_manifest.json"
        )

    print("채택 모델", ck["selected"], "결과", output())
    print(
        "실험노트 C에 시험 결과와 오답 한 건을 적으세요. 오답이 없으면 확신이 가장 낮았던 정답을 쓰세요."
    )


if __name__ == "__main__":
    evaluate()

"""
모듈 설계 평가

weights_only=True 안전 로드, 데이터 해시·분할 번호·평가 모드·검증 로짓 이중 대조까지
시험 세트 채점 전 모든 무결성 관문을 통과하도록 설계해 복원 오류와 데이터 오염을 철저히 차단.
후속 연동용 샘플을 훈련 행(train_ids[0])으로 제한하고 SHA-256 매니페스트를 함께 생성해
인계 신뢰성과 재현성을 동시에 확보.
"""
