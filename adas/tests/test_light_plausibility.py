from adas.planning.signals import LightColor as C, SignalObs
from adas.safety.light_plausibility import LightPlausConfig, plaus_step

CFG = LightPlausConfig()


def run(seq, cfg=CFG, warm=True):
    """Outputs for seq; a leading GREEN is pre-confirmed (first-sight GREEN is not trusted)."""
    mem, out = (), []
    if warm and seq[0] is C.GREEN:
        for _ in range(cfg.n_green):
            _, mem = plaus_step((SignalObs("L", 100.0, C.GREEN),), mem, cfg)
    for c in seq:
        res, mem = plaus_step((SignalObs("L", 100.0, c),), mem, cfg)
        out.append(res[0].color)
    return out


def test_steady_colour_passes_through():
    assert run([C.GREEN] * 5) == [C.GREEN] * 5
    assert run([C.RED] * 5) == [C.RED] * 5


def test_short_red_to_green_glitch_is_held_red():
    n = CFG.n_green - 1
    assert set(run([C.RED] * 5 + [C.GREEN] * n + [C.RED] * 3)) == {C.RED}


def test_persistent_red_to_green_is_accepted_after_n_green():
    out = run([C.RED] * 3 + [C.GREEN] * (CFG.n_green + 2))
    assert out[1 + CFG.n_green] is C.RED and out[2 + CFG.n_green] is C.GREEN


def test_green_to_red_is_red_at_once():
    assert run([C.GREEN] * 3 + [C.RED]) [-1] is C.RED


def test_pending_green_to_yellow_shows_yellow():
    assert run([C.GREEN] * 3 + [C.YELLOW])[-1] is C.YELLOW


def test_illegal_green_to_red_without_amber_holds_red_then_trusts_it():
    out = run([C.GREEN] * 3 + [C.RED] * (CFG.n_confirm + 1))
    assert set(out[3:]) == {C.RED}


def test_illegal_yellow_to_green_is_red_during_distrust():
    out = run([C.YELLOW] * 3 + [C.GREEN] * (CFG.n_green + 1))
    assert out[-1] is C.RED
    out = run([C.YELLOW] * 3 + [C.GREEN] * (CFG.n_green + CFG.n_distrust + 2))
    assert out[-1] is C.GREEN


def test_unknown_is_red_and_legal_cycle_is_not_distrusted():
    assert run([C.UNKNOWN] * 3) == [C.RED] * 3
    seq = [C.GREEN] * 3 + [C.YELLOW] * 10 + [C.RED] * 10 + [C.GREEN] * (CFG.n_green + 2)
    assert run(seq)[-1] is C.GREEN
    assert run([C.RED] * 3 + [C.GREEN] * (CFG.n_green + 2))[-1] is C.GREEN   # R->G is the legal cycle


def test_first_sight_green_is_red_until_n_green():
    out = run([C.GREEN] * (CFG.n_green + 2), warm=False)
    assert set(out[:CFG.n_green - 1]) == {C.RED} and out[-1] is C.GREEN


def test_red_light_that_drops_out_and_returns_green_is_held_red():
    L = lambda c: (SignalObs("L", 100.0, c),)
    mem = ()
    for _ in range(5):
        _, mem = plaus_step(L(C.RED), mem)
    for _ in range(3):                                   # light missing from three frames
        _, mem = plaus_step((), mem)
    res, mem = plaus_step(L(C.GREEN), mem)
    assert res[0].color is C.RED
    for _ in range(CFG.n_keep + 1):                      # forgotten after n_keep: first sight again
        _, mem = plaus_step((), mem)
    assert mem == ()
