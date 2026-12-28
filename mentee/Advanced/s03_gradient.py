# 텐서 연산, 자동 미분(Autograd), 손실 함수 계산을 위한 파이토치 핵심 라이브러리 로드
# - torch : 학습 파라미터 텐서 생성, ReLU 활성화, 역전파, 크로스엔트로피 손실 연산 수행
import torch

# 실행 환경에 맞는 연산 장치 자동 선택을 위한 내부 유틸리티 로드
# - selected_device : 가용 장치 판별 및 변수명 충돌 방지를 위해 별칭으로 가져옴
from utils.core import device as selected_device

"""
단일 은닉 뉴런의 순전파·역전파·경사하강 갱신과 분류 손실 기울기를 검증하는 모듈

0차원 텐서 파라미터로 손실 계산 및 .backward() 역전파를 수행하고,
중앙 차분 근사 기울기로 자동 미분 값을 검산한 뒤 한 스텝 경사하강을 적용.
이후 3클래스 CrossEntropyLoss의 확률·손실·로짓 기울기 관계를 함께 확인
"""

# 모든 텐서가 동일 장치에 위치하도록 연산 장치 단일화 (장치 불일치 오류 방지)
device = selected_device()


def weight(v):
    """스칼라 초기값을 기울기 추적 대상 0차원 텐서 파라미터로 변환해 반환"""
    return torch.tensor(v, device=device, requires_grad=True)


# 단일 학습 사례(입력 2.0, 목표 1.0) 및 2층 스칼라 네트워크 파라미터 초기화
x, target = 2.0, 1.0
w1, b1 = weight(0.5), weight(0.0)
w2, b2 = weight(1.5), weight(0.0)
params = [w1, b1, w2, b2]


def forward():
    """현재 파라미터로 순전파와 절반 제곱오차 손실을 계산해 중간값과 함께 반환"""
    # 은닉층 선형 결합 및 음수 영역 차단을 위한 ReLU 활성화 적용
    z = w1 * x + b1
    a = torch.relu(z)
    pred = w2 * a + b2

    # 미분 시 계수 2가 상쇄되도록 0.5를 곱한 제곱오차 손실 계산 (연산 그래프 유지)
    loss = 0.5 * (pred - target) ** 2
    return z, a, pred, loss


# 첫 순전파 결과 출력 및 손실 기준 역전파 호출로 각 파라미터의 .grad 채우기
z, a, pred, loss = forward()
print("forward", [t.item() for t in (z, a, pred, loss)])

# 계산 그래프를 거슬러 모든 학습 파라미터의 기울기를 일괄 누적
loss.backward()
print("grad", [p.grad.item() for p in params])

# 자동 미분 결과의 정확성을 수치적으로 교차 검증하기 위한 미소 변화량 설정
eps = 0.001


def probe(v):
    """첫 가중치 v만 변화시켰을 때의 순수 파이썬 손실 값을 반환"""
    return 0.5 * (1.5 * max(0.0, v * x) - target) ** 2


# 양방향 오차를 상쇄하는 중앙 차분법으로 w1에서의 수치 기울기 근사
slope = (probe(0.5 + eps) - probe(0.5 - eps)) / (2 * eps)
print("finite difference", round(slope, 4))

# 동일 시점의 기울기 기준으로 파라미터를 한 번씩 갱신하기 위한 학습률 설정
lr = 0.1

# 가중치 갱신 연산이 역전파 그래프에 기록되지 않도록 기울기 추적 비활성화
with torch.no_grad():
    for p in params:
        # 손실 감소 방향으로 학습률만큼 제자리 차감해 텐서 객체 참조 유지
        p -= lr * p.grad
        # 다음 역전파 시 이전 기울기가 누적되는 것을 방지하기 위해 초기화
        p.grad = None
    # 갱신 직후의 예측값과 손실 변화량 재측정
    z, a, pred, loss = forward()

# 갱신된 파라미터 및 한 스텝 이후의 예측·손실 결과 출력
print("updated", [round(p.item(), 4) for p in params])
print("after", round(pred.item(), 5), round(loss.item(), 6))

# 다중 클래스 분류에서 로짓에 대한 CrossEntropyLoss 기울기(확률 - 정답원핫) 확인
logits = torch.tensor([[2.0, 1.0, 0.0]], device=device, requires_grad=True)
y = torch.tensor([1], device=device, dtype=torch.long)
ce = torch.nn.CrossEntropyLoss()(logits, y)
ce.backward()

# 소프트맥스 확률 분포, 교차엔트로피 손실, 로짓 기울기 출력
print("prob", [round(v, 4) for v in logits.softmax(1)[0].tolist()])
print("CE", round(ce.item(), 4))
print("dlogits", [round(v, 4) for v in logits.grad[0].tolist()])

"""
모듈 설계 평가

자동 미분(.backward()) 결과를 중앙 차분 수치 미분으로 직접 검산하고,
torch.no_grad() 문맥 내 제자리 갱신(p -= lr * p.grad)과 기울기 초기화(p.grad = None)까지
경사하강 한 스텝의 필수 안전 절차를 간결하게 구조화.
회귀용 제곱오차 손실에 이어 분류용 CrossEntropyLoss 기울기까지 한 흐름으로 묶어
두 대표 손실 함수의 역전파 직관을 효과적으로 대조.
"""
