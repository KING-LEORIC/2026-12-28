# 전역 배치 크기 및 난수 시드 설정값 참조를 위한 설정 모듈 로드
# - C : 모델 감사(audit) 과정의 재현성 및 배치 크기 일관성 유지
import config as C

# 신경망 텐서 연산을 위한 파이토치 핵심 라이브러리 로드
# - torch : 기본 텐서 연산 및 신경망 모듈 기반 런타임 환경 제공
import torch

# 4교시에서 구현한 데이터 준비 및 Dataset 생성 함수 로드
# - datasets : 표준화가 적용된 훈련·검증 Dataset 반환
# - prepare : 데이터 분할 및 훈련 기준 스케일러 패키지 생성
from s04_data import datasets, prepare

# 계층 정의 및 교차엔트로피 손실 계산을 위한 신경망 모듈 로드
# - nn : Linear, BatchNorm1d, ReLU, Dropout, Sequential 및 functional 손실 함수 제공
from torch import nn

# 연산 장치 선택, 산출 경로 조회, 난수 시드 고정용 내부 유틸리티 로드
# - device : 실행 환경에 맞는 CPU·GPU 장치 자동 반환
# - output : 감사 결과 출력 디렉터리 경로 확인
# - seed_all : 가중치 초기화 및 감사 실행 결과 재현성 보장
from utils.core import device, output, seed_all

"""
표 데이터 분류용 잔차 연결(Residual) MLP 모델 정의 및 사전 감사 모듈

입력 차원을 64로 투영한 뒤 병목(64→32→64) 구조의 독립 잔차 블록 3개를 통과시키고,
16차원으로 압축해 최종 클래스 로짓을 산출하는 Model 클래스를 정의.
audit()으로 계층별 출력 형태, 순전파 손실, Linear 가중치 기울기 정상 흐름을 사전 검증
"""


def stage(n_in, n_out, p):
    """선형 변환·배치 정규화·ReLU·드롭아웃을 순서대로 묶은 기본 블록 반환"""
    return nn.Sequential(
        nn.Linear(n_in, n_out), nn.BatchNorm1d(n_out), nn.ReLU(), nn.Dropout(p)
    )


class ResidualBlock(nn.Module):
    """64차원 특징을 32차원 병목으로 압축·복원한 뒤 입력에 더하는 잔차 블록"""

    def __init__(self):
        """병목 축소·복원 계층 및 정규화·활성화 모듈 초기화"""
        super().__init__()
        # 표현 압축 및 과적합 억제를 위해 64차원을 32차원으로 축소하고 드롭아웃 적용
        self.down = stage(64, 32, 0.2)
        # 입력 텐서([배치, 64])와 잔차 덧셈이 가능하도록 특징 너비를 64로 복원
        self.up = nn.Linear(32, 64)
        self.norm = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()

    def forward(self, x):
        """병목 변환으로 계산한 수정량 delta를 원본 x에 더해 ReLU 통과 결과 반환"""
        z = self.down(x)
        delta = self.norm(self.up(z))
        # 연결(concat) 대신 요소별 덧셈으로 스킵 연결을 형성해 기울기 소실 완화
        return self.relu(x + delta)


class Model(nn.Module):
    """스템·독립 잔차 블록 3개·분류 헤드로 구성된 표 데이터 분류용 신경망"""

    def __init__(self, n_inputs, n_classes, drop=0.0):
        """입력·클래스 수와 선택적 추가 드롭아웃 비율을 받아 전체 계층 구성"""
        super().__init__()
        # 원시 입력을 잔차 블록 공통 폭(64)으로 확장하는 초기 투영층
        self.stem = stage(n_inputs, 64, 0.0)
        # 가중치 공유를 방지하기 위해 ResidualBlock 인스턴스를 매번 새로 생성해 직렬 연결
        self.blocks = nn.Sequential(ResidualBlock(), ResidualBlock(), ResidualBlock())
        # 최종 분류 전 특징을 16차원으로 요약하고 정규화용 드롭아웃 적용
        self.reduce = nn.Linear(64, 16)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(16, n_classes)
        # 후속 실험(7교시)에서 추가 규제 강도를 비교하기 위한 선택적 드롭아웃 계층
        self.dropout = nn.Dropout(drop)

    def forward(self, x):
        """배치 입력을 잔차 블록과 압축층을 거쳐 클래스별 로짓 텐서로 변환"""
        h = self.blocks(self.stem(x))
        h = self.drop(self.relu(self.reduce(h)))
        return self.head(self.dropout(h))


def audit():
    """단일 배치로 계층별 형상, 손실 계산, 역전파 기울기 크기를 사전 점검"""
    # 순환 참조 및 모듈 로드 시 불필요한 의존 방지를 위한 함수 내부 import
    from architectures import inspect_layers

    # 동일한 초기 조건에서 구조 점검 결과를 재현하기 위해 난수 시드 고정
    seed_all(C.SEED)
    pack = prepare()
    d = pack[0]
    train, _ = datasets(pack)

    # 모델 및 단일 검증 배치를 동일 연산 장치로 이동
    model = Model(len(d.columns), len(d.classes)).to(device())
    x = train.x[: C.BATCH_SIZE].to(device())
    y = train.y[: C.BATCH_SIZE].to(device())

    # 배치 정규화 통계 갱신과 드롭아웃 영향을 배제한 채 계층별 구조 검사 수행
    model.eval()
    inspect_layers(model, x, d)

    # 학습 모드로 전환 후 기울기 초기화 및 1회 순전파·역전파 흐름 점검
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(x)
    assert logits.shape == (len(y), len(d.classes))
    loss = nn.functional.cross_entropy(logits, y)
    loss.backward()

    # 모든 선형 계층에 기울기가 단절 없이 전달되는지 노름(norm) 크기로 확인
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Linear):
            print(
                name,
                list(layer.weight.shape),
                "가중치 기울기 크기",
                round(layer.weight.grad.norm().item(), 5),
            )
    print(
        "한 배치 검사",
        list(x.shape),
        "→",
        list(logits.shape),
        "손실",
        round(loss.item(), 5),
    )
    # 감사에 사용된 임시 가중치는 본 학습(6교시)으로 넘기지 않고 새로 초기화 예정
    print("결과", output())


if __name__ == "__main__":
    audit()

"""
모듈 설계 평가

ResidualBlock의 64→32→64 병목 구조와 x + delta 스킵 연결로 파라미터 효율성과 기울기 전달 안정성을 확보.
nn.Sequential에 블록 인스턴스를 3회 개별 생성해 가중치 공유 실수를 차단했으며,
본 학습 전 audit()에서 eval 구조 점검과 train 역전파 기울기 검사를 분리 수행해 결함을 조기에 탐지.
"""
