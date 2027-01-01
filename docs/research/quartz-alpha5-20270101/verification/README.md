# 체스 기보 96판과 최종 검산

[운용 보고](../CHESS.md) · [판정식과 Elo](../ELO.md) · [장기 훈련 조건](../TRANSITION.md) · [지문](pgn.json)

|파일|구성|용도|
|---|---|---|
|[opponent.pgn](opponent.pgn)|8판|G0와 Stockfish 16|
|[self.pgn](self.pgn)|8판|동일 G0 두 복제본의 자기대국|
|[eval.pgn](eval.pgn)|16판|8 ms 대조, G1 대 G0|
|[fixed.pgn](fixed.pgn)|64판|가상 4블록 대조, G1 대 G0, 뒤에 이어 둔 4판 포함|

모든 대국의 처음 8 ply는 고정 개시다. PGN에서 Extended가 yes인 4판은 300 ply 이후 캐시를 비웠다. 사전 등록한 원 대조의 미완주는 [그대로 유지한다](../FIXED.json). PGN을 새로 읽고 초기 상태부터 총 12,725 ply의 UCI 수순과 최종 승무패를 전수 대조했다. 최초 내보내기에서 무승부 문자열이 잘려 검산이 중단됐다. 표기를 바로잡고 전부 다시 내보냈다. 원시 승패 정수, 훈련 자료, 평가 점수는 바뀌지 않았다.

## 체스 규칙 검산

고정 개시를 제외한 11,957 ply를 대상으로 모든 합법적 즉시 메이트를 찾았다. Quartz가 움직일 때의 기회 61회 모두 메이트를 택했다. Stockfish가 마무리한 8회는 별도다. 상대의 다음 한 수에 메이트된 69건에서 바로 앞 수만 바꿔 즉시 메이트를 피할 수 있는 경우는 0건이었다. 더 앞선 수의 전술·전략 오류는 남아 있다. [집계](TACTICS.json)의 없는 카운터 키는 0이다.

G1의 두 평가에서 승격 152회 중 룩 115회, 퀸 24회, 나이트 6회, 비숍 7회였다. G0와 G1 전체에서 퀸 이외 승격 233회를 모두 검사했다. 실제 승격과 같은 출발·도착점의 퀸 승격을 비교하고, 그 수로 즉시 승리하거나 모든 합법 응수에 대해 다음 수로 메이트가 가능한지 확인했다. [승격 대조](PROMOTION.json)에서 양쪽 모두 증명된 경우 1건, 둘 다 단기 증명이 없는 경우 232건이었다. 퀸으로 바꾸면 이 한정된 강제승이 새로 생기는 사례는 없었다. 장기 가치를 보장하지 않는다. 후속 A6RULES에서 행동 인코딩과 프로모션별 방문분포를 분리할 이유가 있다.

## 증명 학습과 검증

[대응 실험 요약](metrics.json)의 V1은 V0에 비해 9개 대응 중 8개에서 동가치 352개 국면의 가치 MSE가 낮았다. 동일 가중 평균은 1.49825에서 1.00505로 32.92% 감소했다. 차등 419개 국면의 선택 후회는 0.99072에서 1.00743으로 1.69% 커졌다. 이는 게임별 승률이나 독립 확증을 뜻하지 않는다.

코드와 DAG 검증 커밋은 d78ccf1df734d49f5bd2472bbe88a747acbf8386이다. 별도 전체 체크아웃에서 2,143개 통과, 10개 건너뜀, 하위 시험 3개 통과였다. [전용 공개 CI](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53141017060)에서 25개 Python 파일의 Ruff 검사와 105개 시험이 통과했다. [기존 CI](https://github.com/cosmosapjw-quantum/quartz/actions/runs/53141016919)의 release Rust 시험과 real-loop smoke도 성공했다. 전체 Python 작업은 보존된 audit139.py의 147행 구문 문제와 과거 형식 문제로 Ruff에서 중단됐다.

이 검산 자료 폴더는 코드·DAG가 확정된 뒤 추가했다. 아래 두 프로그램은 저장소 루트에서 D5를 docs/research/quartz-alpha5-20270101로 설정하고 chess 1.11.2를 설치한 Python으로 실행한다.

### tactics.py

~~~python
import chess
import chess.pgn
import os
import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(os.environ["D5"]) / "verification"


def mate1(b):
    acc = []
    for m in b.legal_moves:
        if not b.gives_check(m):
            continue
        b.push(m)
        if b.is_checkmate():
            acc.append(m.uci())
        b.pop()
    return acc


def alternative(b):
    for m in b.legal_moves:
        b.push(m)
        safe = b.is_game_over() or not mate1(b)
        b.pop()
        if safe:
            return m.uci()
    return None


records = defaultdict(Counter)
ex = []
for part in ["opponent", "self", "eval", "fixed"]:
    with (root / (part + ".pgn")).open() as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            b = g.board()
            turns = list(g.mainline_moves())
            for i, m in enumerate(turns):
                actor = g.headers["White" if b.turn else "Black"]
                r = records[part + "/" + actor]
                if i >= 8:
                    r["n"] += 1
                    if m.promotion:
                        r["promote_" + chess.piece_symbol(m.promotion)] += 1
                    wins = mate1(b)
                    if wins:
                        r["mate1"] += 1
                        if m.uci() not in wins:
                            r["mate1_missed"] += 1
                            ex.append(
                                dict(
                                    section=part,
                                    round=g.headers["Round"],
                                    ply=i,
                                    who=actor,
                                    m=m.uci(),
                                    win=wins,
                                    fen=b.fen(),
                                )
                            )
                    if i == len(turns) - 2 and g.headers["EndRule"] == "CHECKMATE":
                        b.push(m)
                        assert turns[i + 1].uci() in mate1(b)
                        b.pop()
                        r["mated_next"] += 1
                        avoid = alternative(b)
                        if avoid:
                            r["avoidable_next"] += 1
                            ex.append(
                                dict(
                                    section=part,
                                    round=g.headers["Round"],
                                    ply=i,
                                    who=actor,
                                    m=m.uci(),
                                    avoid=avoid,
                                    fen=b.fen(),
                                )
                            )
                b.push(m)
            assert b.result() == g.headers["Result"]
assert sum(r["n"] for r in records.values()) == 11957
print(json.dumps(dict(records=records, examples=ex), indent=1))
~~~

### promotion.py

~~~python
import os
import json
import chess
import chess.pgn
from collections import Counter
from pathlib import Path

root = Path(os.environ["D5"]) / "verification"


def mate1(b):
    for m in b.legal_moves:
        if not b.gives_check(m):
            continue
        b.push(m)
        ok = b.is_checkmate()
        b.pop()
        if ok:
            return m.uci()
    return None


def proof(b, m):
    b.push(m)
    try:
        if b.is_game_over():
            return [] if b.is_checkmate() else None
        tree = []
        for r in b.legal_moves:
            b.push(r)
            win = None if b.is_game_over() else mate1(b)
            b.pop()
            if win is None:
                return None
            tree.append([r.uci(), win])
        return tree
    finally:
        b.pop()


counts = Counter()
witness = []
for part in ["opponent", "self", "eval", "fixed"]:
    with (root / (part + ".pgn")).open() as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            b = g.board()
            for i, m in enumerate(g.mainline_moves()):
                if i >= 8 and m.promotion and m.promotion != chess.QUEEN:
                    actor = g.headers["White" if b.turn else "Black"]
                    q = chess.Move(m.from_square, m.to_square, chess.QUEEN)
                    assert q in b.legal_moves
                    actual, other = proof(b, m), proof(b, q)
                    counts[
                        actor
                        + "/"
                        + str(actual is not None)
                        + "/"
                        + str(other is not None)
                    ] += 1
                    if actual is None and other is not None:
                        witness.append(
                            dict(
                                section=part,
                                round=g.headers["Round"],
                                ply=i,
                                actor=actor,
                                move=m.uci(),
                                queen=q.uci(),
                                tree=other,
                                fen=b.fen(),
                            )
                        )
                b.push(m)
print(json.dumps(dict(counts=counts, witness=witness), indent=1))
~~~
