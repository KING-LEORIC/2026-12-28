# 전역 시드, 학습률, 레벨, 타깃 열 참조를 위한 설정 모듈 로드
# - C : 반복 실험 조건 및 인계 모델 메타데이터 일관성 유지
import config as C

# 시드별 평가 지표 평균 계산을 위한 수치 계산 라이브러리 로드
# - np : mean(axis=0)으로 3개 시드의 평균 F1·손실 산출
import numpy as np

# 체크포인트 로드·저장, 텐서 변환, 추론 모드 제어용 파이토치 핵심 라이브러리 로드
# - torch : best.pt 검증, frozen.pt 텐서 패키징, relu·allclose 검증 수행
import torch

# 기준선 분류기 학습 및 데이터 분할·전처리 패키지 로더 참조
# - baseline : 로지스틱 회귀 검증 성능(ref) 측정
# - prepare : 데이터 분할·스케일러 패키지 생성
from s04_data import baseline, prepare

# 6교시 전체 학습·조기 종료 루틴 참조
# - fit : 각 조건과 시드 조합별 모델 학습 및 최적 상태 반환
from s06_train import fit

# 실험 기록, 산출물 저장, 메타데이터 생성용 내부 유틸리티 로드
# - note : 실험노트 B 섹션 작성 안내 기록
# - output : 산출물 폴더 경로 조회
# - save_csv : compare.csv, ranking.csv 등 표 결과 저장
# - save_pt : 확정 인계 모델(frozen.pt) 저장
# - settings : 현재 실행 환경·설정 딕셔너리 생성
# - write_json : compare_plan.json, run.json 기록
from utils.core import note, output, save_csv, save_pt, settings, write_json

# 자동 근거 문서 갱신 함수 로드
# - progress : 7교시 시작·완료 상태와 실험 요약을 실행근거.md에 반영
from utils.evidence import progress

"""
다중 조건·다중 시드 비교로 최적 모델을 동결(freeze)하고 잔차 연결 효과를 검증하는 모듈

base/raw/drop/slow 4가지 조건을 3개 시드로 반복 학습해 평균 검증 Macro F1·손실 기준으로
우승 DNN 조건을 고르고, 기준선(로지스틱 회귀)과 비교해 최종 인계 모델(frozen.pt)을 확정.
이어서 동일 파라미터 수의 A(일반)·B(잔차) 경로 모델을 짝지어 학습해 스킵 연결 효과를 대조
"""


def trial_configs():
    """기준 조건 대비 전처리·드롭아웃·학습률을 하나씩 변형한 4개 실험 설정 반환"""
    base = dict(lr=C.LEARNING_RATE, scaled=True, drop=0.0)
    # 기준 모델 내부 가림은 유지한 채 마지막 특징 추가 드롭아웃만 25%로 독립 실험
    extra = 0.25
    return {
        "base": base,
        "raw": dict(base, scaled=False),
        "drop": dict(base, drop=extra),
        "slow": dict(base, lr=C.LEARNING_RATE / 10),
    }


def compare():
    """4개 조건×3개 시드 비교 학습과 잔차 연결 짝 실험을 수행하고 frozen.pt 저장"""
    pack = prepare()
    d, tr, va, te, scaler = pack

    # 이미 확정된 모델(frozen.pt)의 재실행 덮어쓰기 방지
    if (output() / "frozen.pt").exists():
        raise SystemExit(
            "확정된 모델이 있습니다. 8교시로 이동하거나 새 RUN_NAME으로 4교시부터 진행하세요."
        )

    history_file = output() / "best.pt"
    if not history_file.exists():
        raise SystemExit("같은 RUN_NAME으로 6교시부터 실행하세요.")

    # 6교시 기준 실행과 데이터 해시·컬럼·설정 일치 여부 확인으로 비교 공정성 확보
    previous = torch.load(history_file, map_location="cpu", weights_only=True)
    now = settings()
    if (
        previous["sha256"] != d.digest
        or previous["columns"] != d.columns
        or previous["classes"] != d.classes
        or any(
            previous[k] != now[k]
            for k in ("seed", "batch_size", "lr", "epochs", "level", "device")
        )
    ):
        raise SystemExit(
            "6교시와 자료 또는 실험 조건이 달라졌습니다. 6교시를 다시 실행하세요."
        )

    # 수 분 소요되는 반복 학습 전에 사용자 설계 신경망(MyNet) 구조 결함 조기 차단
    count = check_design(len(d.columns), len(d.classes))
    model, ref_acc, ref = baseline(pack)
    configs = trial_configs()

    # 중복 시드로 인한 가짜 분산 측정 방지를 위해 서로 다른 3개 시드 보장
    seeds = [C.SEED, *C.EXTRA_SEEDS]
    if len(set(seeds)) != 3 or len(seeds) != 3:
        raise SystemExit("대표 시드 하나와 서로 다른 추가 시드 두 개가 필요합니다.")

    note(
        7,
        "B. 실행 전에 정한 선정 기준과 비교 조건을 기록하세요. 시험 자료는 아직 열지 않습니다.",
    )
    run = settings()
    run.update(seeds=seeds, configs=configs, sha256=d.digest, ml_f1=ref, ml_acc=ref_acc)
    write_json("compare_plan.json", run)
    progress(pack, "7교시 시작", plan=run)

    rows, rank, reps = [], {}, {}
    for name, cfg in configs.items():
        values = []
        for seed in seeds:
            best, log, _ = fit(pack, seed, **cfg)
            r = best["row"]
            values.append((r["val_f1"], r["val_loss"]))
            rows.append(
                dict(
                    name=name,
                    seed=seed,
                    **cfg,
                    best_epoch=r["epoch"],
                    end_epoch=best["end"],
                    val_loss=r["val_loss"],
                    val_acc=r["val_acc"],
                    val_f1=r["val_f1"],
                    seconds=best["seconds"],
                )
            )
            # 사후 유리한 시드 선별(cherry-picking) 방지를 위해 대표 시드 결과만 고정 보관
            if seed == C.SEED:
                reps[name] = best
            save_csv("compare.csv", rows)
            print(
                f"{len(rows):2d}/12  {name:5}  seed={seed}  검증 F1={r['val_f1']:.4f}  손실={r['val_loss']:.5f}",
                flush=True,
            )
        f1, loss = np.mean(values, axis=0)
        # 튜플 좌측 우선 비교 특성을 이용해 F1 최대화, 동점 시 손실 최소화(-loss) 정렬
        rank[name] = (float(f1), -float(loss))

    # 평균 검증 F1 최고, 동점 시 평균 손실 최저 조건을 최종 DNN 후보로 선정
    winner = max(rank, key=rank.get)

    # 로지스틱 회귀 기준선을 명확히 상회할 때만 DNN 채택 (동점 시 단순 모델 ML 우선)
    choice = "DNN" if rank[winner][0] > ref else "ML"

    # 가장 유리한 시드가 아닌 사전 고정 대표 시드(C.SEED) 체크포인트 사용
    final = reps[winner]
    run.update(
        dnn=winner,
        selected=choice,
        best_epoch=final["row"]["epoch"],
        summary={k: dict(mean_f1=v[0], mean_loss=-v[1]) for k, v in rank.items()},
    )

    project, project_summary = paired_experiment(pack, seeds, count)
    run["project"] = project_summary

    # 8교시 독립 평가 및 추론 복원에 필요한 가중치·스케일러·분할·ML 파라미터 통합 동결
    frozen = dict(
        project=project,
        version=1,
        training_approved=False,
        purpose="classroom",
        level=C.LEVEL,
        config=configs[winner],
        winner=winner,
        state=final["state"],
        val_logits=final["logits"],
        selected=choice,
        columns=d.columns,
        classes=d.classes,
        digest=d.digest,
        target=C.TARGET_COLUMN,
        mean=torch.tensor(scaler.mean_),
        std=torch.tensor(scaler.scale_),
        val_ids=va.tolist(),
        test_ids=te.tolist(),
        seed=C.SEED,
        ml_w=torch.tensor(model.coef_),
        ml_b=torch.tensor(model.intercept_),
        ml_class=model.classes_.tolist(),
        epoch=final["row"]["epoch"],
    )
    write_json("run.json", run)
    save_csv("ranking.csv", [dict(name=k, **v) for k, v in run["summary"].items()])
    progress(pack, "7교시 완료", plan=run)

    # 근거 문서 후미 추가 기록용 헬퍼 지연 로드
    from utils.evidence import write

    write(
        f"\n### 내 신경망 · 잔차 연결 검증\n\n너비 {WIDTH} · 독립 블록 2개 · 각 {count:,}개 파라미터 · 5회 학습"
        f"\n\n시드별 B − A 검증 Macro F1 차이의 평균 {project_summary['mean_delta_f1']:+.5f}"
        "\n\nB와 대표 시드를 미리 고정했습니다. 인계 모델은 앞의 선택 규칙을 유지합니다.\n",
        "a",
    )
    save_pt("frozen.pt", frozen)
    print("검증으로 정한 DNN 조건", winner, "채택 모델", choice)
    print("B의 선정 근거를 채우세요.", output() / "실행근거.md")


# 7교시 후반부(내 신경망 잔차 연결 짝 실험) 전용 데이터셋 로드 함수 참조
# - datasets : 표준화된 훈련·검증 Dataset 반환
from s04_data import datasets

# 6교시 평가 및 단일 배치 학습 함수 재사용
# - evaluate : 검증 세트 손실·정확도·Macro F1·로짓 계산
# - train_batch : 단일 배치 순전파·역전파·가중치 갱신 수행
from s06_train import evaluate, train_batch

# 사용자 설계 신경망 모듈 정의용 파이토치 신경망 패키지 로드
# - nn : Linear, BatchNorm1d, ReLU, Dropout, Sequential 구성
from torch import nn

# 연산 장치 선택 및 난수 시드 고정용 내부 유틸리티 로드
# - device : 실행 환경 가용 장치 반환
# - seed_all : A·B 모델 동일 초기 가중치·배치 순서 보장
from utils.core import device, seed_all

# 시드 기반 미니배치 순회 생성기 로드
# - batches : 훈련 데이터를 동일 시드 순서로 배치 분할
from utils.data_loader import batches

# 병목 내부 너비 선택값 (8 또는 16 중 택일, 선택 근거를 실험노트 B-2에 기록)
WIDTH = 16


class Block(nn.Module):
    """입력 32칸을 width칸으로 압축 후 32칸으로 복원하며 skip 여부에 따라 잔차 덧셈을 수행하는 블록"""

    def __init__(self, width, skip):
        """병목 축소·복원 계층과 잔차 연결 활성화 여부를 초기화"""
        super().__init__()
        self.skip = skip
        self.down = nn.Sequential(
            nn.Linear(32, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(0.2)
        )
        # 원본 입력(32칸)과 잔차 덧셈이 가능하도록 병목 특징 너비를 32로 복원
        self.up = nn.Linear(width, 32)

    def forward(self, x):
        """A 경로는 수정량 delta만, B 경로는 원본 x + delta 합을 ReLU 통과시켜 반환"""
        delta = self.up(self.down(x))
        # 잔차 연결 미사용(A) 경로는 변환 결과만 전달
        if not self.skip:
            return torch.relu(delta)
        # 잔차 연결(B) 경로는 원본 특징에 수정량을 먼저 더한 뒤 비선형 활성화 적용
        return torch.relu(x + delta)


class MyNet(nn.Module):
    """동일 파라미터 수에서 스킵 연결 규칙만 A/B로 대조하는 경량 신경망"""

    def __init__(self, inputs, classes, width, skip):
        """입력·클래스 수와 병목 너비, 잔차 연결 여부를 받아 전체 계층 구성"""
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(inputs, 32), nn.ReLU())
        # 가중치 공유를 방지하기 위해 Block 인스턴스를 각각 새로 생성해 직렬 연결
        self.blocks = nn.Sequential(Block(width, skip), Block(width, skip))
        self.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, classes))

    def forward(self, x):
        """입력을 스템·병목 블록 2개·분류 헤드 순으로 통과시켜 클래스 로짓 반환"""
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)


def require(ok, text):
    """조건 불충족 시 원인 안내 메시지와 함께 실행을 즉시 중단하는 검증 헬퍼"""
    if not ok:
        raise SystemExit(text)


@torch.no_grad()
def check_design(inputs=16, classes=7):
    """장시간 학습 전 MyNet의 복원 차원·블록 독립성·잔차 수식을 사전 검증하고 파라미터 수 반환"""
    require(WIDTH in (8, 16), "WIDTH는 8 또는 16을 고르세요.")
    seed_all(C.SEED)
    x = torch.randn(8, 32)
    first = Block(WIDTH, True).eval()

    # up 계층 입출력 차원(width -> 32) 정상 여부 선제 확인
    require(
        isinstance(getattr(first, "up", None), nn.Linear)
        and (first.up.in_features, first.up.out_features) == (WIDTH, 32),
        "① self.up이 안쪽 너비를 받아 32칸을 반환하는지 확인하세요.",
    )
    first(x)

    # skip=False(A)와 True(B) 양쪽 경로의 블록 독립성과 출력 수치 동등성 검사
    for skip in (False, True):
        model = MyNet(inputs, classes, WIDTH, skip).eval()
        blocks = getattr(model, "blocks", None)
        require(
            isinstance(blocks, nn.Sequential) and len(blocks) == 2,
            "③ self.blocks에 서로 다른 블록 두 개를 차례로 넣으세요.",
        )
        a, b = blocks
        # 파라미터 객체 교집합 검사로 동일 블록 인스턴스 중복 참조 차단
        require(
            isinstance(a, Block)
            and isinstance(b, Block)
            and not set(a.parameters()).intersection(b.parameters()),
            "③ 같은 객체를 두 번 사용했습니다. Block을 각각 생성하세요.",
        )
        for block in blocks:
            require(block.skip == skip, "③ 각 블록에 현재의 skip 값을 전달하세요.")
            delta = block.up(block.down(x))
            actual = block(x)
            expected = (x + delta if skip else delta).clamp_min(0)
            require(
                isinstance(actual, torch.Tensor)
                and actual.shape == x.shape
                and torch.allclose(actual, expected),
                "② B에서 원래 특징과 수정량을 먼저 더한 다음 ReLU를 적용하세요.",
            )
        out = model(torch.zeros(8, inputs))
        require(
            out.shape == (8, classes), "마지막 층의 너비는 품종 수와 같아야 합니다."
        )

    n = sum(p.numel() for p in model.parameters())
    print(
        f"구조 통과 | {inputs} → 32 → [32 → {WIDTH} → 32] × 2 → 16 → {classes} | 각 {n:,}개"
    )
    print(f"검사 배치 8건 | [8, {inputs}] → [8, {classes}] | 독립 블록 2개")
    return n


def paired_experiment(pack, seeds, count):
    """동일 시드 출발점에서 A(비잔차)와 B(잔차)를 5에폭씩 짝지어 학습하고 비교 결과 반환"""
    d = pack[0]
    train, valid = datasets(pack, scaled=True)
    rows, gaps = [], []
    chosen = None

    for seed in seeds:
        scores = []
        for label, skip in (("A", False), ("B", True)):
            # 초기 가중치와 배치 순서를 동일하게 맞춰 스킵 연결 차이만 순수 비교
            seed_all(seed)
            loader = batches(train, C.BATCH_SIZE, seed)
            net = MyNet(len(d.columns), len(d.classes), WIDTH, skip).to(device())
            opt = torch.optim.Adam(net.parameters(), lr=C.LEARNING_RATE)
            for epoch in range(5):
                for batch, (x, y) in enumerate(loader):
                    train_batch(net, opt, x, y)
                    # 다음 zero_grad 호출 전 남아 있는 첫 배치 stem 기울기 크기를 기록
                    if epoch == 0 and batch == 0:
                        grad = net.stem[0].weight.grad.norm().item()
            logits, loss, acc, f1 = evaluate(net, valid)
            scores.append(f1)
            rows.append(
                dict(
                    seed=seed,
                    path=label,
                    width=WIDTH,
                    blocks=2,
                    params=count,
                    epochs=5,
                    first_grad=grad,
                    val_loss=loss,
                    val_acc=acc,
                    val_f1=f1,
                )
            )
            print(
                f"{label} · 시드 {seed} · 첫 층 기울기 {grad:.5f} · 검증 손실 {loss:.5f} · Macro F1 {f1:.5f}",
                flush=True,
            )
            # 결과 편향 방지를 위해 사전 지정한 B 경로와 대표 시드(C.SEED)만 저장
            if skip and seed == C.SEED:
                chosen = dict(
                    width=WIDTH,
                    blocks=2,
                    seed=seed,
                    epochs=5,
                    params=count,
                    state={k: v.detach().cpu() for k, v in net.state_dict().items()},
                    val_logits=logits.clone(),
                )
        gaps.append(scores[1] - scores[0])

    save_csv("residual_compare.csv", rows)
    summary = dict(
        width=WIDTH,
        blocks=2,
        params=count,
        seeds=seeds,
        epochs=5,
        scaled=True,
        optimizer="Adam",
        lr=C.LEARNING_RATE,
        path="B",
        mean_delta_f1=sum(gaps) / len(gaps),
    )
    print(f"같은 시드의 검증 Macro F1 차이(B − A) 평균 {summary['mean_delta_f1']:+.5f}")
    return chosen, summary


if __name__ == "__main__":
    # CLI 플래그 파싱용 표준 라이브러리 지연 로드
    # - argparse : --check 옵션으로 구조 검증만 단독 실행할 수 있도록 분기
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true", help="블록만 점검하고 학습은 시작하지 않습니다."
    )
    if parser.parse_args().check:
        check_design()
    else:
        compare()

"""
모듈 설계 평가

다중 시드 평균 기반 조건 선택과 대표 시드 고정 동결(frozen.pt)로
우연한 시드 선별 및 시험 데이터 누수를 구조적으로 차단.
후반부 paired_experiment()는 파라미터 수·초기화·배치 순서를 완전히 고정하고
잔차 연결(x + delta) 유무만 변수로 분리해 통제 실험의 인과 해석 신뢰도를 확보.
"""
