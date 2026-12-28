# 텐서 연산 및 활성화 함수 활용을 위한 파이토치 핵심 라이브러리 로드
# - torch : 단일·배치 텐서 생성, 요소별 곱셈, 행렬 내적, ReLU 활성화 연산 수행
import torch

# 실행 환경에 맞는 연산 장치 자동 선택을 위한 내부 유틸리티 로드
# - selected_device : CPU·GPU 등 가용 장치 판별 및 변수명 충돌 방지를 위해 별칭으로 가져옴
from utils.core import device as selected_device

"""
단일 뉴런 연산과 배치 행렬 연산의 동작 원리를 단계별로 검증하는 모듈

입력 1개에 대한 가중합·편향·ReLU 활성화 과정을 먼저 확인한 뒤,
여러 입력을 행으로 쌓은 2차원 텐서에 동일한 뉴런을 일괄 적용해
벡터 연산에서 행렬 연산으로 확장되는 구조를 실습
"""

# 모든 텐서가 동일 장치에 위치하도록 연산 장치 확정 (장치 불일치 오류 방지)
device = selected_device()
print("장치", device)

# 단일 사례 테스트용 입력값·가중치·편향 텐서 생성 및 장치 할당
x = torch.tensor([2.0, 1.0], device=device)
w = torch.tensor([0.5, -1.0], device=device)
b = torch.tensor(0.25, device=device)

# 입력값과 가중치의 대응 위치별 곱셈으로 각 특성의 기여도 분리 계산
parts = x * w

# 분리된 기여도를 모두 합산한 뒤 편향을 한 번만 더해 가중합 산출 (편향 중복 합산 방지)
z = parts.sum() + b

# 원본 가중합 z는 보존하면서 음수 영역만 0으로 차단하는 비선형 활성화 적용
a = torch.relu(z)

# 중간 기여도와 최종 가중합·활성화 값을 파이썬 기본 자료형으로 변환해 결과 검증
print("parts", parts.tolist())
print("z, a", z.item(), a.item())

# 두 개의 입력 사례를 행 방향으로 결합해 한 번의 연산으로 처리할 배치 행렬 구성
X = torch.stack([x, torch.tensor([1.0, 2.0], device=device)])

# 각 입력 행과 가중치 벡터의 내적 수행 후 단일 편향을 브로드캐스팅으로 일괄 합산
Z = X @ w + b

# 배치 전체의 가중합 결과에서 음수 구간만 일괄 제거
A = torch.relu(Z)

# 행렬 곱 차원 호환성 확인 및 배치 단위 최종 연산 결과 출력
print("shapes", list(X.shape), list(w.shape))
print("Z", Z.tolist(), "A", A.tolist())

"""
모듈 설계 평가

단일 샘플의 요소별 연산(parts -> z -> a)에서 다중 샘플의 행렬 연산(X @ w + b -> A)으로
자연스럽게 확장되도록 구성되어 뉴런의 수학적 정의와 배치 처리 원리를 직관적으로 연결.
초기 단계에서 연산 장치를 단일 변수로 고정해 모든 텐서에 일관되게 전달함으로써
실행 환경 차이로 인한 런타임 장치 불일치 오류를 구조적으로 방지.
"""
