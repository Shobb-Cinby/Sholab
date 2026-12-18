"""Zero-dependency property-based & stateful shrinking test engine (Python 3.12 stdlib)."""
from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import os
import random
import string
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ShrinkNode[T]:
    value: T
    shrinks: Callable[[], Iterable[ShrinkNode[T]]] = lambda: ()
    def map[U](self, fn: Callable[[T], U]) -> ShrinkNode[U]:
        return ShrinkNode(fn(self.value), lambda: (c.map(fn) for c in self.shrinks()))
class Strategy[T]:
    def __init__(self, draw_fn: Callable[[random.Random], ShrinkNode[T]]) -> None: self._draw = draw_fn  # noqa: E501,E704
    def draw(self, rng: random.Random) -> ShrinkNode[T]: return self._draw(rng)  # noqa: E704
    def map[U](self, fn: Callable[[T], U]) -> Strategy[U]: return Strategy(lambda r: self._draw(r).map(fn))  # noqa: E501,E704
    def flatmap[U](self, fn: Callable[[T], Strategy[U]]) -> Strategy[U]:
        def _bind(n: ShrinkNode[T], s: int) -> ShrinkNode[U]:
            sub = fn(n.value).draw(random.Random(s))
            return ShrinkNode(sub.value, lambda: [*(_bind(c, s) for c in n.shrinks()), *sub.shrinks()])  # noqa: E501
        return Strategy(lambda rng: _bind(self._draw(rng), rng.getrandbits(64)))
    def filter(self, pred: Callable[[T], bool]) -> Strategy[T]:
        def _filt(n: ShrinkNode[T]) -> ShrinkNode[T]:
            return ShrinkNode(n.value, lambda: (_filt(c) for c in n.shrinks() if pred(c.value)))
        def _draw(rng: random.Random) -> ShrinkNode[T]:
            for _ in range(200):
                if pred((cand := self._draw(rng)).value): return _filt(cand)  # noqa: E701
            raise RuntimeError("Strategy.filter exhausted 200 attempts")
        return Strategy(_draw)
def just[T](value: T) -> Strategy[T]: return Strategy(lambda _: ShrinkNode(value))  # noqa: E704
def booleans() -> Strategy[bool]:
    t_node = ShrinkNode(True, lambda: [ShrinkNode(False)])
    return Strategy(lambda rng: t_node if rng.getrandbits(1) else ShrinkNode(False))
def _int_node(val: int, origin: int) -> ShrinkNode[int]:
    def _shrinks() -> Iterable[ShrinkNode[int]]:
        if val == origin: return  # noqa: E701
        yield _int_node(origin, origin)
        cur, seen = origin + ((val - origin) // 2 if abs(val - origin) > 1 else 0), {origin, val}
        while cur not in seen:
            seen.add(cur)
            yield _int_node(cur, origin)
            step = (val - cur) // 2 if abs(val - cur) > 1 else 0
            cur = (val - step) if step else (val - 1 if val > origin else val + 1)
    return ShrinkNode(val, _shrinks)
def integers(min_value: int = 0, max_value: int = 100) -> Strategy[int]:
    origin = 0 if min_value <= 0 <= max_value else (min_value if min_value > 0 else max_value)
    return Strategy(lambda rng: _int_node(rng.randint(min_value, max_value), origin))
def sampled_from[T](items: Sequence[T]) -> Strategy[T]:
    if not items: raise ValueError("sampled_from requires non-empty sequence")  # noqa: E701
    return integers(0, len(items) - 1).map(lambda idx: items[idx])
def _list_node[T](nodes: list[ShrinkNode[T]], min_size: int) -> ShrinkNode[list[T]]:
    def _shrinks() -> Iterable[ShrinkNode[list[T]]]:
        k, n = len(nodes) // 2, len(nodes)
        while k >= 1:
            if n - k >= min_size:
                for i in range(0, n - k + 1, k): yield _list_node(nodes[:i] + nodes[i + k :], min_size)  # noqa: E501,E701
            k //= 2
        for i, elem in enumerate(nodes):
            for c in elem.shrinks(): yield _list_node([*nodes[:i], c, *nodes[i + 1 :]], min_size)  # noqa: E701
    return ShrinkNode([x.value for x in nodes], _shrinks)
def lists[T](elements: Strategy[T], *, min_size: int = 0, max_size: int = 10) -> Strategy[list[T]]:
    return Strategy(lambda rng: _list_node([elements.draw(rng) for _ in range(rng.randint(min_size, max_size))], min_size))  # noqa: E501
def text(alphabet: str = string.ascii_letters + string.digits + "_-./", *, min_size: int = 0, max_size: int = 24) -> Strategy[str]:  # noqa: E501
    return just("") if not alphabet else lists(sampled_from(alphabet), min_size=min_size, max_size=max_size).map("".join)  # noqa: E501
def tuples(*strategies: Strategy[Any]) -> Strategy[tuple[Any, ...]]:
    def _tup(ns: list[ShrinkNode[Any]]) -> ShrinkNode[tuple[Any, ...]]:
        return ShrinkNode(tuple(n.value for n in ns), lambda: (_tup([*ns[:i], c, *ns[i + 1 :]]) for i, n in enumerate(ns) for c in n.shrinks()))  # noqa: E501
    return Strategy(lambda rng: _tup([s.draw(rng) for s in strategies]))
def dicts[K, V](keys: Strategy[K], values: Strategy[V], *, min_size: int = 0, max_size: int = 8) -> Strategy[dict[K, V]]:  # noqa: E501
    return lists(tuples(keys, values), min_size=min_size, max_size=max_size).map(dict)
def one_of[T](*strategies: Strategy[T]) -> Strategy[T]:
    return integers(0, len(strategies) - 1).flatmap(lambda idx: strategies[idx])
def _kw_strategy(spec: dict[str, Strategy[Any]]) -> Strategy[dict[str, Any]]:
    names = list(spec.keys())
    return tuples(*(spec[k] for k in names)).map(lambda vs: dict(zip(names, vs, strict=True)))
async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    res = fn(*args, **kwargs)
    return await res if inspect.iscoroutine(res) else res
def _seed_cfg(explicit: int | None) -> tuple[int, bool]:
    if explicit is not None: return (explicit, True)  # noqa: E701
    env = os.environ.get("CMS_PROP_SEED")
    return (int(env), True) if env else (20261130, False)
def _fail_note(tag: str, name: str, ex_seed: int, detail: str, err: Exception) -> Exception:
    note = f"[prop_engine] {tag} {name}: CMS_PROP_SEED={ex_seed} {detail}"
    print(note, file=sys.stderr)
    err.add_note(note)
    return err
def property_test(examples: int = 80, *, seed: int | None = None, max_shrinks: int = 150, **strategies: Strategy[Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:  # noqa: E501
    kw_gen = _kw_strategy(strategies)
    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        sig = inspect.signature(fn)
        kept = [p for name, p in sig.parameters.items() if name not in strategies]
        async def _aw(*args: Any, **fkw: Any) -> None:
            base, pinned = _seed_cfg(seed)
            master = random.Random(base)
            for idx in range(examples):
                ex_seed = base if (pinned and idx == 0) else master.getrandbits(48)
                cur = kw_gen.draw(random.Random(ex_seed))
                try: await _call(fn, *args, **fkw, **cur.value)  # noqa: E701
                except Exception as err:
                    last, rem, more = err, max_shrinks, True
                    while more and rem > 0:
                        more = False
                        for cand in cur.shrinks():
                            rem -= 1
                            try: await _call(fn, *args, **fkw, **cand.value)  # noqa: E701
                            except Exception as e2: cur, last, more = cand, e2, True; break  # noqa: E701,E702
                            if rem <= 0: break  # noqa: E701
                    raise _fail_note("FAIL", fn.__name__, ex_seed, f"shrunk={cur.value!r}", last) from None  # noqa: E501
        def _sw(*args: Any, **fkw: Any) -> None:
            base, pinned = _seed_cfg(seed)
            master = random.Random(base)
            for idx in range(examples):
                ex_seed = base if (pinned and idx == 0) else master.getrandbits(48)
                cur = kw_gen.draw(random.Random(ex_seed))
                try: fn(*args, **fkw, **cur.value)  # noqa: E701
                except Exception as err:
                    last, rem, more = err, max_shrinks, True
                    while more and rem > 0:
                        more = False
                        for cand in cur.shrinks():
                            rem -= 1
                            try: fn(*args, **fkw, **cand.value)  # noqa: E701
                            except Exception as e2: cur, last, more = cand, e2, True; break  # noqa: E701,E702
                            if rem <= 0: break  # noqa: E701
                    raise _fail_note("FAIL", fn.__name__, ex_seed, f"shrunk={cur.value!r}", last) from None  # noqa: E501
        out: Any = functools.wraps(fn)(_aw if inspect.iscoroutinefunction(fn) else _sw)
        out.__signature__ = sig.replace(parameters=kept)
        return out  # type: ignore[no-any-return]
    return _decorator
def rule(**strategies: Strategy[Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def _mark(fn: Callable[..., Any]) -> Callable[..., Any]:
        fn._prop_rule = _kw_strategy(strategies)  # type: ignore[attr-defined]
        return fn
    return _mark
def invariant(fn: Callable[..., Any]) -> Callable[..., Any]:
    fn._prop_inv = True  # type: ignore[attr-defined]
    return fn
class RuleBasedStateMachine:
    async def setup(self) -> None: pass  # noqa: E704
    async def teardown(self) -> None: pass  # noqa: E704
    @classmethod
    async def run_async(cls, *, steps: int = 25, runs: int = 30, concurrency: int = 1, seed: int | None = None) -> None:  # noqa: E501
        members = inspect.getmembers(cls, predicate=callable)
        rules = [(n, m._prop_rule) for n, m in members if hasattr(m, "_prop_rule")]
        invs = [m for _, m in members if hasattr(m, "_prop_inv")]
        base, pinned = _seed_cfg(seed)
        master = random.Random(base)
        async def _replay(tr: list[list[tuple[str, ShrinkNode[dict[str, Any]]]]]) -> None:
            inst = cls()
            try:
                await _call(inst.setup)
                for batch in tr:
                    if len(batch) == 1: await _call(getattr(inst, batch[0][0]), **batch[0][1].value)  # noqa: E701
                    else: await asyncio.gather(*(_call(getattr(inst, r), **k.value) for r, k in batch))  # noqa: E501,E701
                    for inv_fn in invs: await _call(inv_fn, inst)  # noqa: E701
            finally:
                with contextlib.suppress(Exception): await _call(inst.teardown)  # noqa: E701
        for r_idx in range(runs):
            r_seed = base if (pinned and r_idx == 0) else master.getrandbits(48)
            rng = random.Random(r_seed)
            trace = [[(rn, rg.draw(rng)) for rn, rg in (rules[rng.randrange(len(rules))] for _ in range(rng.randint(1, max(1, concurrency))))] for _ in range(steps)]  # noqa: E501
            try: await _replay(trace)  # noqa: E701
            except Exception as err:
                last, k = err, max(1, len(trace) // 2)
                while k >= 1 and len(trace) > 1:
                    i = 0
                    while i <= len(trace) - k and len(trace) > 1:
                        if not (cand := trace[:i] + trace[i + k :]): break  # noqa: E701
                        try: await _replay(cand); i += k  # noqa: E701,E702
                        except Exception as e2: trace, last = cand, e2  # noqa: E701
                    k //= 2
                for bi, batch in enumerate(trace):
                    for ai, (rn, kn) in enumerate(batch):
                        more = True
                        while more:
                            more = False
                            for sk in kn.shrinks():
                                cb = [*batch[:ai], (rn, sk), *batch[ai + 1 :]]
                                try: await _replay([*trace[:bi], cb, *trace[bi + 1 :]])  # noqa: E701
                                except Exception as e3: kn, batch[ai], last, more = sk, (rn, sk), e3, True; break  # noqa: E501,E701,E702
                pretty = [[(r, k.value) for r, k in b] for b in trace]
                raise _fail_note("SM_FAIL", cls.__name__, r_seed, f"trace={pretty!r}", last) from None  # noqa: E501
    @classmethod
    def run(cls, *, steps: int = 25, runs: int = 30, concurrency: int = 1, seed: int | None = None) -> None:  # noqa: E501
        asyncio.run(cls.run_async(steps=steps, runs=runs, concurrency=concurrency, seed=seed))
