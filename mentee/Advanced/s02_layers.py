# 텐서 생성, 행렬 연산, 수치 일치 검증을 위한 파이토치 핵심 라이브러리 로드
# - torch : 2차원 텐서 생성, 전치·내적, ReLU 활성화, 부동소수점 근사 비교 수행
import torch

# 계층 구조 추상화 클래스 대조 검증을 위한 신경망 모듈 로드
# - nn : 직접 구현한 선형 변환과 프레임워크 기본 Linear 계층의 동등성 확인
from torch import nn

# 실행 환경에 맞는 연산 장치 자동 선택을 위한 내부 유틸리티 로드
# - selected_device : 가용 장치 판별 및 변수명 충돌 방지를 위해 별칭으로 가져옴
from utils.core import device as selected_device

"""
2층 신경망으로 XOR 문제를 해결하고 비선형 활성화의 필요성을 검증하는 모듈

은닉층 ReLU 적용 시 XOR 분류가 가능함을 확인한 뒤,
활성화를 제거한 두 선형층이 단일 아핀 변환으로 축약됨을 수식과 결과로 대조하고
nn.Linear 내부 연산이 직접 구현한 X @ W.T + b와 일치하는지 검증
"""

# 모든 텐서 간 장치 불일치 오류 방지를 위해 연산 장치 단일화
device = selected_device()

# XOR 진리표 네 입력 사례와 대응 정답 레이블 텐서 정의
X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], device=device)
y = torch.tensor([0, 1, 1, 0], device=device)

# 두 입력이 서로 다른 방향([1, -1], [-1, 1])으로 활성화되도록 은닉층·출력층 파라미터 설정
W1 = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], device=device)
b1 = torch.zeros(2, device=device)
W2 = torch.tensor([[1.0, 1.0]], device=device)
b2 = torch.tensor([-0.5], device=device)

# 은닉층 가중합 계산 (행 기준 입력과 열 기준 가중치 정렬을 위해 W1 전치 적용)
Z = X @ W1.T + b1

# [4, 2] 배치 전체에 ReLU를 일괄 적용해 반대 부호 반응을 0으로 차단
H = torch.relu(Z)

# 은닉 뉴런 활성화 합산 후 임계 기준 편향(-0.5) 반영으로 [4, 1] 출력 점수 산출
score = H @ W2.T + b2

# 출력 점수 0 초과 여부를 정수형 클래스 레이블(0 또는 1)로 변환
pred = (score[:, 0] > 0).long()

# 계층별 중간 표현과 최종 예측 결과 출력
print("Z", Z.tolist())
print("H", H.tolist())
print("score", score[:, 0].tolist())
print("pred", pred.tolist())

# 비선형 활성화 제거 시 나타나는 선형 붕괴 현상 확인용 대조 출력 계산
linear = Z @ W2.T + b2

# 열벡터 기준 합성 순서(W1 먼저 적용 후 W2 적용)에 맞춰 두 가중치 행렬 결합
W = W2 @ W1

# 첫 번째 편향에 두 번째 가중치를 적용하고 두 번째 편향을 더해 단일 합성 편향 산출
b = W2 @ b1 + b2

# 합성된 단일 선형층의 출력 계산 및 기존 2층 선형 출력과의 수치적 동등성 검증
merged = X @ W.T + b
print("without relu", linear[:, 0].tolist())
print("same", torch.allclose(linear, merged))

# PyTorch 표준 nn.Linear와 수동 행렬 계산 결과의 일치 여부 대조를 위한 계층 생성
hidden = nn.Linear(2, 2).to(device)

# 가중치 주입 과정에서 불필요한 그래디언트 추적 방지를 위해 no_grad 컨텍스트 사용
with torch.no_grad():
    hidden.weight.copy_(W1)
    hidden.bias.copy_(b1)

# 수동 구현 결과와 nn.Linear 출력 일치 확인 및 XOR 정답 개수 집계
print("linear check", torch.allclose(hidden(X), Z))
print("correct", (pred == y).sum().item())

"""
모듈 설계 평가

XOR 문제를 매개로 ReLU가 있는 2층 신경망과 없는 2층 신경망을 직접 대조해
비선형 활성화가 모델 표현력을 만드는 핵심 조건임을 코드로 입증.
W2 @ W1 합성 결과 검증과 nn.Linear 가중치 직접 주입 대조를 함께 배치해
수학적 전치 규칙과 프레임워크 내부 구현 간의 연결을 명확히 확인.
"""
