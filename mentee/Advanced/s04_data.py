# 전역 하이퍼파라미터(배치 크기, 난수 시드) 참조를 위한 설정 모듈 로드
# - C : 재현 가능한 배치 분할 및 실행 설정값 일괄 참조
import config as C

# 표 데이터 배열 연산 호환성 및 향후 확장 대비를 위한 수치 계산 라이브러리 로드
# - np : 현재 파일 내 직접 호출 없음 (기존 템플릿 호환 유지용)
import numpy as np

# 데이터셋 텐서 변환을 위한 파이토치 핵심 라이브러리 로드
# - torch : 특성 행렬의 float32 변환 및 정답 레이블의 long 타입 변환 수행
import torch

# 신경망 비교 기준선(Baseline) 구축을 위한 선형 분류 모델 로드
# - LogisticRegression : 동일 분할·전처리 데이터로 전통 ML 성능 하한선 측정
from sklearn.linear_model import LogisticRegression

# 분류 성능 지표 계산을 위한 평가 함수 로드
# - accuracy_score : 검증 세트 전체 정답률 산출
from sklearn.metrics import accuracy_score

# 특성 스케일 불균형 해소를 위한 표준화 전처리기 로드
# - StandardScaler : 훈련 행 평균·표준편차 기준의 정규화 변환 수행
from sklearn.preprocessing import StandardScaler

# 파이토치 배치 로더 규격 준수를 위한 데이터셋 추상 클래스 로드
# - Dataset : 인덱스 접근(__getitem__)과 길이 반환(__len__) 인터페이스 구현
from torch.utils.data import Dataset

# 분할 결과 및 검증 지표 산출물 저장을 위한 내부 유틸리티 로드
# - save_csv : 행 번호별 train/valid/test 분할 매핑 파일 기록
# - write_json : 특성·클래스 목록, 해시, 배치 크기, 기준선 성능 메타데이터 저장
from utils.core import save_csv, write_json

# 데이터 분할, 미니배치 생성, 불균형 대응 지표 계산용 내부 유틸리티 로드
# - batches : 데이터셋을 지정 크기와 시드로 미니배치 단위 순회
# - macro : 클래스 불균형 영향을 배제하는 Macro F1 점수 계산
# - split_rows : 전체 표 행 번호를 훈련·검증·시험 세트로 분할
from utils.data_loader import batches, macro, split_rows

# 원본 테이블 읽기 및 무결성 검증 결과 반환용 내부 유틸리티 로드
# - read_table : 특성 행렬, 정답 벡터, 컬럼·클래스 정보 및 파일 해시 로드
from utils.data_validator import read_table

"""
표 데이터 분할, 누수 없는 표준화 전처리, 기준선 모델 학습 및 산출물 저장을 수행하는 모듈

원본 데이터를 train/val/test로 나눈 뒤 훈련 행만으로 StandardScaler 기준을 맞추고,
PyTorch Dataset 래핑과 미니배치 구성을 검증.
동일 분할로 로지스틱 회귀 기준 성능을 측정해 data_check.json과 split.csv로 기록
"""


class Rows(Dataset):
    """표 데이터의 특성 행렬과 정답 벡터를 PyTorch Dataset 규격으로 감싸는 클래스"""

    def __init__(self, x, y):
        """입력 특성과 정답을 모델 연산용 텐서 자료형으로 변환해 보관"""
        # 신경망 가중치 연산용 실수형(float32) 및 CrossEntropyLoss 요구 정수형(long) 지정
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        """데이터셋에 포함된 전체 샘플 수 반환"""
        return len(self.y)

    def __getitem__(self, i):
        """동일 인덱스 i의 특성 벡터와 정답 레이블을 쌍으로 묶어 반환"""
        return self.x[i], self.y[i]


def prepare():
    """원본 표를 분할하고 훈련 행에만 맞춘 표준화 기준과 함께 패키지로 반환"""
    d = read_table()
    train, val, test = split_rows(d)

    # 검증·시험 정보 누수(data leakage) 방지를 위해 훈련 행 번호만 추출
    base = d.X[train]

    # 훈련 데이터의 통계량(평균·표준편차)만으로 스케일러 기준 확정
    scaler = StandardScaler().fit(base)
    return d, train, val, test, scaler


def datasets(pack, scaled=True):
    """전처리 패키지를 훈련·검증용 Rows 데이터셋 쌍으로 변환해 반환"""
    d, train, val, _, scaler = pack

    def select(ids):
        """지정 행 번호를 추출하고 옵션에 따라 훈련 기준 스케일링을 적용해 Dataset 생성"""
        x = d.X[ids]
        # 검증 행에도 fit 없이 transform만 적용해 훈련 분포 기준 일관성 유지
        if scaled:
            x = scaler.transform(x)
        return Rows(x, d.y[ids])

    return select(train), select(val)


def baseline(pack):
    """동일한 훈련·검증 분할로 로지스틱 회귀 기준 모델을 학습하고 성능 지표 반환"""
    # 이후 신경망과의 공정한 성능 비교를 위해 동일한 분할 및 스케일러 재사용
    d, train, val, _, scaler = pack
    x_train = scaler.transform(d.X[train])
    y_train = d.y[train]

    # 수렴 실패 방지를 위해 최대 반복 횟수를 넉넉히(2000) 설정
    model = LogisticRegression(max_iter=2000)

    # 검증 행을 철저히 배제한 채 훈련 데이터로만 기준 분류기 학습
    model.fit(x_train, y_train)

    # 검증 행에 동일 스케일링을 적용해 예측값 산출 및 정확도·Macro F1 계산
    pred = model.predict(scaler.transform(d.X[val]))
    return (
        model,
        float(accuracy_score(d.y[val], pred)),
        macro(d.y[val], pred, len(d.classes)),
    )


if __name__ == "__main__":
    # 데이터 분할·스케일러 준비 및 훈련·검증 Dataset 구성
    pack = prepare()
    d, tr, va, te, sc = pack
    train, valid = datasets(pack)

    # 단일 샘플 형태 및 분할 행 수 확인
    print("첫 행의 입력과 정답", train[0])
    print("분할", len(tr), len(va), len(te))

    # 미니배치 분할 결과와 마지막 배치 크기 검증
    sizes = [len(y) for x, y in batches(train, C.BATCH_SIZE, C.SEED)]
    print("배치 크기", sizes, "마지막 입력", (sizes[-1], len(d.columns)))

    # 전통 ML 기준선 성능 측정 및 출력
    _, acc, f1 = baseline(pack)
    print(f"로지스틱 회귀 검증 정확도 {acc:.2%}  Macro F1 {f1:.4f}")

    # 데이터 무결성 해시, 분할 정보, 기준선 성능을 JSON 메타데이터로 기록
    write_json(
        "data_check.json",
        dict(
            features=d.columns,
            classes=d.classes,
            sha256=d.digest,
            split=[len(tr), len(va), len(te)],
            batch_sizes=sizes,
            ml_acc=acc,
            ml_f1=f1,
        ),
    )

    # 재현성 확보 및 후속 실험의 동일 분할 공유를 위해 행별 분할 매핑 CSV 저장
    save_csv(
        "split.csv",
        [
            dict(row_id=int(i), split=name)
            for name, ids in [("train", tr), ("valid", va), ("test", te)]
            for i in ids
        ],
    )

"""
모듈 설계 평가

prepare()에서 훈련 행(d.X[train])만으로 StandardScaler를 적합(fit)해
검증·시험 데이터 누수를 구조적으로 차단.
데이터 분할 정보(split.csv)와 해시·기준선 성능(data_check.json)을 함께 영속화해
이후 신경망 모델 실험과의 재현 가능한 공정 비교 기반을 확보.
"""
