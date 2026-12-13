import numpy as np
import pandas as pd
import pytest

from vgsales.evaluation.murphy import (
    THRESHOLD,
    breakpoints,
    murphy_curve,
    murphy_dominance,
    murphy_integral,
    murphy_table,
    murphy_thresholds,
)


@pytest.fixture
def sample() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y = np.expm1(rng.normal(0.5, 0.6, size=400))
    x = np.expm1(np.log1p(y) + rng.normal(0.0, 0.4, size=400))
    return x, y


def elementary(x: np.ndarray, y: np.ndarray, level: float, theta: np.ndarray):
    sign = (y < x).astype(float)[:, None] - level
    jump = (theta[None, :] < x[:, None]).astype(float) - (
        theta[None, :] < y[:, None]
    ).astype(float)
    return (sign * jump).mean(axis=0)


def pinball(x: np.ndarray, y: np.ndarray, level: float) -> float:
    u = y - x
    return float(np.mean(np.maximum(level * u, (level - 1.0) * u)))


def test_curve_matches_the_elementary_scores(sample) -> None:
    x, y = sample
    theta = np.r_[-1.0, np.quantile(np.r_[x, y], np.linspace(0, 1, 25)), 1e6]
    for level in (0.1, 0.5, 0.8):
        np.testing.assert_allclose(
            murphy_curve(x, y, level, theta), elementary(x, y, level, theta), atol=1e-14
        )
    curve = murphy_curve(x, y, 0.5, theta)
    assert (curve >= 0).all()
    # Zero below every value and from the largest value on.
    assert curve[0] == 0.0 and curve[-1] == 0.0
    assert murphy_curve(x, y, 0.5, [max(x.max(), y.max())])[0] == 0.0


@pytest.mark.parametrize("level", [0.05, 0.25, 0.5, 0.75, 0.95])
def test_integral_is_the_pinball_loss(sample, level: float) -> None:
    x, y = sample
    assert murphy_integral(x, y, level) == pytest.approx(pinball(x, y, level))


def test_order_preserving_maps_relabel_the_thresholds(sample) -> None:
    x, y = sample
    theta = murphy_thresholds(np.r_[x, y], 40)
    in_units = murphy_curve(x, y, 0.7, theta)
    on_logs = murphy_curve(np.log1p(x), np.log1p(y), 0.7, np.log1p(theta))
    np.testing.assert_allclose(in_units, on_logs, atol=1e-14)
    # The integral depends on the scale: on logs it is the log pinball loss.
    log_integral = murphy_integral(np.log1p(x), np.log1p(y), 0.7)
    assert log_integral == pytest.approx(pinball(np.log1p(x), np.log1p(y), 0.7))
    assert log_integral != pytest.approx(murphy_integral(x, y, 0.7))


def test_perfect_forecast_dominates(sample) -> None:
    x, y = sample
    perfect = murphy_dominance(y, x, y, 0.6)
    assert perfect.a_dominates and not perfect.b_dominates
    assert perfect.max_excess_a == 0.0
    assert perfect.integral_a == 0.0
    assert perfect.integral_b == pytest.approx(pinball(x, y, 0.6))
    swapped = murphy_dominance(x, y, y, 0.6)
    assert (swapped.a_dominates, swapped.b_dominates) == (False, True)
    assert swapped.max_excess_a == pytest.approx(perfect.max_excess_b)
    same = murphy_dominance(x, x.copy(), y, 0.6)
    assert same.a_dominates and same.b_dominates
    assert set(perfect.to_dict()) >= {"level", "n", "a_dominates", "integral_b"}


def test_crossing_curves_dominate_neither_way() -> None:
    y = np.array([0.1, 0.2, 0.3, 5.0, 6.0, 7.0])
    # A is exact for the small releases and too high for the large ones;
    # B the other way round.
    a = np.array([0.1, 0.2, 0.3, 9.0, 10.0, 11.0])
    b = np.array([1.0, 1.1, 1.2, 5.0, 6.0, 7.0])
    result = murphy_dominance(a, b, y, 0.5)
    assert not result.a_dominates and not result.b_dominates
    assert result.max_excess_a > 0 and result.max_excess_b > 0
    theta = breakpoints(a, b, y)
    table = murphy_table({"a": a, "b": b}, y, 0.5, theta)
    assert (table["a"] < table["b"]).any() and (table["a"] > table["b"]).any()
    # The pinball loss weights every threshold equally in units and prefers B.
    assert result.integral_b < result.integral_a


def test_thresholds_and_table(sample) -> None:
    x, y = sample
    values = np.r_[x, y]
    theta = murphy_thresholds(values, 30)
    assert theta.shape == (30,)
    assert theta[0] == pytest.approx(values.min())
    assert theta[-1] == pytest.approx(values.max())
    np.testing.assert_allclose(np.diff(np.log1p(theta)), np.diff(np.log1p(theta))[0])
    linear = murphy_thresholds(values, 5, log_scale=False)
    np.testing.assert_allclose(np.diff(linear), np.diff(linear)[0])
    table = murphy_table({"model": x, "perfect": y}, y, 0.5, theta)
    assert list(table.columns) == ["model", "perfect"]
    assert table.index.name == THRESHOLD
    np.testing.assert_allclose(table["perfect"], 0.0)
    np.testing.assert_allclose(table["model"], murphy_curve(x, y, 0.5, theta))


def test_murphy_figure(sample, tmp_path) -> None:
    pytest.importorskip("matplotlib")
    from vgsales.evaluation.murphy import MAX_FIGURE_FORECASTS, plot_murphy_diagrams

    x, y = sample
    frames = []
    for level in (0.5, 0.9):
        theta = murphy_thresholds(np.r_[x, y], 50)
        table = murphy_table({"point": x, "model": 1.1 * x}, y, level, theta)
        frames.append(table.reset_index().assign(fractile=level))
    curves = pd.concat(frames, ignore_index=True)
    path = tmp_path / "murphy.png"
    fig = plot_murphy_diagrams(curves, reference="point", path=path)
    assert path.is_file()
    panels = [ax for ax in fig.axes if ax.get_title(loc="left")]
    assert [ax.get_title(loc="left") for ax in panels] == [
        "Fractile 0.50",
        "Fractile 0.90",
    ]
    assert fig.legends[0].get_texts()[-1].get_text() == "point"
    with pytest.raises(ValueError, match="not a column"):
        plot_murphy_diagrams(curves, reference="other")
    wide = curves.assign(
        **{f"rule {k}": curves["model"] for k in range(MAX_FIGURE_FORECASTS)}
    )
    with pytest.raises(ValueError, match="at most"):
        plot_murphy_diagrams(wide, reference="point")


def test_invalid_arguments(sample) -> None:
    x, y = sample
    with pytest.raises(ValueError, match="strictly between"):
        murphy_curve(x, y, 1.0, [0.0])
    with pytest.raises(TypeError, match="number"):
        murphy_curve(x, y, "0.5", [0.0])
    with pytest.raises(ValueError, match="equal length"):
        murphy_curve(x[:-1], y, 0.5, [0.0])
    with pytest.raises(ValueError, match="finite"):
        murphy_curve(np.r_[x[:-1], np.nan], y, 0.5, [0.0])
    with pytest.raises(ValueError, match="thresholds must be finite"):
        murphy_curve(x, y, 0.5, [np.inf])
    with pytest.raises(ValueError, match=">= 2"):
        murphy_thresholds(y, 1)
    with pytest.raises(TypeError, match="integer"):
        murphy_thresholds(y, 10.0)
    with pytest.raises(ValueError, match="exceed -1"):
        murphy_thresholds([-2.0, 1.0], 10)
    with pytest.raises(ValueError, match="non-negative"):
        murphy_dominance(x, y, y, 0.5, tol=-1.0)
    with pytest.raises(ValueError, match="must not be empty"):
        murphy_table({}, y, 0.5, [0.0])
    with pytest.raises(ValueError, match="at least one"):
        breakpoints()
    assert murphy_integral([1.0], [1.0], 0.5) == 0.0
