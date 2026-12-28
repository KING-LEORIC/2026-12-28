# 학습 소요 시간 정밀 측정을 위한 표준 라이브러리 로드
# - time : CUDA/CPU 동기화 이후의 실제 학습 경과 시간(perf_counter) 계산
import time

# 최적 가중치 스냅샷의 독립 보관을 위한 깊은 복사 유틸리티 로드
# - deepcopy : 후속 에폭 갱신이 best 상태 딕셔너리를 덮어쓰는 현상 방지
from copy import deepcopy

# 에폭, 배치 크기, 학습률, 조기 종료 기준, 시드 참조용 설정 모듈 로드
# - C : 실험 전역 하이퍼파라미터 일관 적용
import config as C

# 손실 유한성(NaN/Inf) 판별을 위한 수치 계산 라이브러리 로드
# - np : isfinite() 검사로 발산 시 즉시 중단 처리
import numpy as np

# 텐서 연산, 최적화기, 스케줄러, 추론 모드 제어를 위한 파이토치 핵심 라이브러리 로드
# - torch : no_grad 평가, AdamW 옵티마이저, StepLR 스케줄러, 텐서 결합 연산 수행
import torch

# 4교시 데이터 분할·스케일링 및 Dataset 생성 함수 로드
# - datasets : scaled 옵션에 따른 훈련·검증 Dataset 반환
# - prepare : 데이터 분할 및 훈련 기준 스케일러 패키지 생성
from s04_data import datasets, prepare

# 5교시에서 정의한 잔차 MLP 분류 모델 로드
# - Model : 입력·클래스 수와 추가 드롭아웃 비율을 받는 신경망 클래스
from s05_model import Model

# 교차엔트로피 손실 및 계층 타입 판별용 신경망 모듈 로드
# - nn : functional.cross_entropy 계산 및 named_modules 내 Linear 계층 필터링
from torch import nn

# 장치 선택, 기록, 산출물 저장, 시드 고정, 동기화용 내부 유틸리티 로드
# - device : 실행 환경에 맞는 연산 장치 반환
# - note : 실험노트 마크다운 항목 기록
# - output : 실험 산출물 저장 디렉터리 경로 반환
# - save_csv : 에폭별 학습 로그 CSV 기록
# - save_pt : 최적 모델 체크포인트(best.pt) 저장
# - seed_all : 재현 가능한 난수 시드 일괄 고정
# - settings : 현재 실행 설정 메타데이터 딕셔너리 반환
# - sync : 정확한 시간 측정을 위한 비동기 장치 연산 동기화
# - write_json : 설정 및 첫 스텝 추적 정보 JSON 기록
from utils.core import (
    device,
    note,
    output,
    save_csv,
    save_pt,
    seed_all,
    settings,
    sync,
    write_json,
)

# 미니배치 생성 및 Macro F1 평가 지표 계산용 내부 유틸리티 로드
# - batches : 지정 시드와 크기로 훈련 데이터를 미니배치 단위 순회
# - macro : 클래스 불균형 영향을 완화하는 Macro F1 점수 계산
from utils.data_loader import batches, macro

"""
잔차 MLP 모델의 미니배치 학습, 조기 종료(Early Stopping), 체크포인트 저장을 수행하는 모듈

AdamW 옵티마이저와 StepLR 스케줄러로 에폭별 학습·평가를 진행하고,
첫 스텝의 계층별 기울기 노름과 에폭별 손실·정확도·Macro F1 로그를 기록.
검증 손실이 최저인 시점의 가중치를 CPU 텐서로 고정해 best.pt로 저장하고 시각화 산출물 생성
"""


def make_tools(model, lr):
    """가중치 감쇠를 적용한 AdamW 옵티마이저와 단계별 학습률 감쇠 스케줄러 반환"""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    return opt, scheduler


@torch.no_grad()
def evaluate(model, ds):
    """평가 모드에서 전체 데이터셋 손실·정확도·Macro F1과 로짓을 계산해 반환"""
    # 드롭아웃 비활성화 및 배치 정규화 누적 통계 고정을 위해 eval 모드 전환
    model.eval()
    # 메모리 부담 완화를 위해 1024건 단위로 분할 추론 후 CPU에서 합산
    scores = torch.cat([model(x.to(device())).cpu() for x in ds.x.split(1024)])
    loss = nn.functional.cross_entropy(scores, ds.y).item()
    pred = scores.argmax(1)
    acc = (pred == ds.y).double().mean().item()
    f1 = macro(ds.y.numpy(), pred.numpy(), scores.shape[1])
    # NaN·Inf 발산 발생 시 무의미한 후속 학습 방지를 위해 즉시 종료
    if not np.isfinite(loss):
        raise SystemExit(
            "손실이 유한하지 않습니다. 입력 단위, 표준화와 학습률을 점검하세요."
        )
    return scores, loss, acc, f1


def train_batch(model, opt, x, y, trace=False):
    """단일 미니배치 순전파·역전파·가중치 갱신을 수행하고 필요 시 첫 스텝 통계 반환"""
    model.train()
    x, y = x.to(device()), y.to(device())

    # 이전 배치 기울기 누적 오염 방지 및 메모리 효율 확보를 위해 None으로 초기화
    opt.zero_grad(set_to_none=True)
    logits = model(x)
    loss = nn.functional.cross_entropy(logits, y)

    # 현재 배치 손실을 모든 학습 파라미터로 역전파해 기울기 계산
    loss.backward()

    # 첫 갱신 직전의 계층별 기울기 크기와 첫 가중치 변화량 추적
    if trace:
        grad = {
            name: layer.weight.grad.norm().item()
            for name, layer in model.named_modules()
            if isinstance(layer, nn.Linear)
        }
        first = next(model.parameters())
        before, slope = first[0, 0].item(), first.grad[0, 0].item()

    opt.step()

    if trace:
        stats = dict(
            before=before,
            gradient=slope,
            after=first[0, 0].item(),
            batch_loss=loss.item(),
            layer_norms=grad,
        )
        print(
            f"첫 가중치 {before:.6f}  기울기 {slope:.6f}  갱신 뒤 {stats['after']:.6f}"
        )
        return stats


def fit(pack, seed, lr, scaled=True, drop=0.0, live=False):
    """전체 에폭 학습과 조기 종료를 수행하고 최적 모델 상태·로그·첫 스텝 기록 반환"""
    seed_all(seed)
    d = pack[0]

    # 비정상 학습 설정으로 인한 무의미한 실행 사전 차단
    if C.EPOCHS < 1 or lr <= 0 or C.PATIENCE < 1:
        raise SystemExit("EPOCHS, 학습률, PATIENCE를 양수로 지정하세요.")

    train, valid = datasets(pack, scaled)
    loader = batches(train, C.BATCH_SIZE, seed)
    model = Model(len(d.columns), len(d.classes), drop).to(device())
    opt, scheduler = make_tools(model, lr)
    history, best, waiting, updates = [], None, 0, 0
    first = None

    # 비동기 연산 대기를 정리해 순수 학습 소요 시간만 정확히 계측
    sync()
    start = time.perf_counter()

    for epoch in range(C.EPOCHS + 1):
        lr_now = opt.param_groups[0]["lr"]
        # 0회는 학습 전 기준선 측정용이므로 실제 파라미터 갱신 건너뜀
        if epoch:
            for x, y in loader:
                record = train_batch(model, opt, x, y, trace=live and updates == 0)
                if record is not None:
                    first = record
                    write_json("first_step.json", record)
                updates += 1
            if scheduler is not None:
                scheduler.step()

        _, tl, ta, _ = evaluate(model, train)
        scores, vl, va, vf = evaluate(model, valid)
        row = dict(
            epoch=epoch,
            updates=updates,
            lr=lr_now,
            train_loss=tl,
            val_loss=vl,
            train_acc=ta,
            val_acc=va,
            val_f1=vf,
            w00=next(model.parameters())[0, 0].item(),
        )
        history.append(row)

        if live:
            save_csv("training_log.csv", history)
            print(
                f"{epoch:02d}회  훈련 {ta:7.2%}  검증 {va:7.2%}  검증 손실 {vl:.5f}  F1 {vf:.4f}",
                flush=True,
            )

        # 학습 전 출발점(0회)은 최적 모델 후보에서 제외
        if epoch == 0:
            continue

        # 검증 손실 갱신 시에만 깊은 복사로 안전하게 체크포인트 스냅샷 보존
        if best is None or vl < best["row"]["val_loss"]:
            state = deepcopy(model.state_dict())
            best = dict(state=state, row=row.copy(), logits=scores.clone())
            waiting = 0
        else:
            waiting += 1

        # 연속 미개선 횟수가 허용 한계(PATIENCE)에 도달하면 과적합 방지를 위해 학습 중단
        should_stop = waiting >= C.PATIENCE
        if should_stop:
            break

    sync()
    # 장치 종속성 제거 및 CPU 환경 호환 로드를 위해 가중치 분리·이전
    best["state"] = {k: v.detach().cpu() for k, v in best["state"].items()}
    best["seconds"] = time.perf_counter() - start
    best["end"] = history[-1]["epoch"]
    return best, history, first


def main():
    """실험 폴더 잠금 확인 후 전체 학습을 실행하고 체크포인트·그래프·근거 문서 생성"""
    # 모듈 import 시 불필요한 시각화 의존 로딩을 피하기 위해 내부 지연 import 적용
    from utils.evidence import progress
    from utils.visualization import curves, gradients

    pack = prepare()
    # 이미 확정된 모델(frozen.pt)의 덮어쓰기를 방지하는 보호 가드
    if (output() / "frozen.pt").exists():
        raise SystemExit(
            "이미 모델이 확정된 폴더입니다. 새 실험은 .env의 RUN_NAME을 바꾸고 4교시부터 진행하세요."
        )

    # 실험 재현 및 사후 감사에 필요한 설정·데이터 분할·해시 정보 통합 기록
    meta = settings()
    meta.update(
        split=[len(p) for p in pack[1:4]],
        columns=pack[0].columns,
        classes=pack[0].classes,
        sha256=pack[0].digest,
    )
    write_json("train_config.json", meta)
    note(6, "A. 데이터, 가설, 관찰할 지표를 적으세요. 숫자는 실행 후 확인합니다.")
    progress(pack, "6교시 시작")

    # 본 학습 수행 후 최적 가중치·학습 곡선·초기 기울기 시각화 산출
    best, history, first = fit(pack, C.SEED, C.LEARNING_RATE, live=True)
    save_pt("best.pt", dict(**best, **meta))
    curves(history, best["row"]["epoch"])
    gradients(first["layer_norms"])
    progress(pack, "6교시 완료", history, best["row"])

    print(
        "검증 손실 최저 회차",
        best["row"]["epoch"],
        "마지막 회차",
        best["end"],
        "갱신 횟수",
        history[-1]["updates"],
    )
    print("A의 관찰 결과를 채우세요.", output() / "실행근거.md")


if __name__ == "__main__":
    main()

"""
모듈 설계 평가

배치 단위 기울기 초기화(set_to_none=True), 역전파, 갱신 순서를 명확히 분리하고,
0회 기준선 측정·유한 손실 검사·frozen.pt 덮어쓰기 방지 가드로 학습 안정성을 확보.
검증 손실 기준 최적 상태를 deepcopy 후 CPU 텐서로 직렬화해 환경 독립적 재현성을 보장.
"""
