"""seed.yaml / PRD v1.2: 수학 함수 → 2D·3D 그래프 (LangGraph ReAct + Streamlit).

설치:
  pip install streamlit python-dotenv langchain-openai langgraph langchain-core sympy numpy matplotlib
  streamlit run streamlit_math_graph_app.py
  python streamlit_math_graph_app.py   # 자동으로 위 명령으로 다시 실행됨

IDE에서 'Run Python File'만 쓸 경우, 반드시 python으로 실행하거나 터미널에서 streamlit run을 쓰세요.

환경: .env에 OPENAI_API_KEY (모델 gpt-5-mini, temperature 등 샘플링 파라미터 미사용)
"""

from __future__ import annotations

import io
import json
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — projection='3d' 등록
from sympy import Abs, E, Symbol, cos, exp, lambdify, log, pi, sin, sqrt, tan
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

import streamlit as st

load_dotenv()

# plot_2d_* / plot_3d_function 에서 x·y 구간을 생략할 때 사용
DEFAULT_X_MIN = -10.0
DEFAULT_X_MAX = 10.0
DEFAULT_Y_MIN = -10.0
DEFAULT_Y_MAX = 10.0


def _resolve_2d_x_range(x_min: float | None, x_max: float | None) -> tuple[bool, str, float, float]:
    if x_min is None and x_max is None:
        return True, "", DEFAULT_X_MIN, DEFAULT_X_MAX
    if x_min is None or x_max is None:
        return (
            False,
            "x_min과 x_max는 둘 다 생략(기본 [-10,10])하거나 둘 다 지정하세요.",
            0.0,
            0.0,
        )
    a, b = float(x_min), float(x_max)
    if b <= a:
        return False, "x_max는 x_min보다 커야 합니다.", 0.0, 0.0
    return True, "", a, b


def _resolve_2d_y_range(y_min: float | None, y_max: float | None) -> tuple[bool, str, float, float]:
    if y_min is None and y_max is None:
        return True, "", DEFAULT_Y_MIN, DEFAULT_Y_MAX
    if y_min is None or y_max is None:
        return (
            False,
            "y_min과 y_max는 둘 다 생략(기본 [-10,10])하거나 둘 다 지정하세요.",
            0.0,
            0.0,
        )
    a, b = float(y_min), float(y_max)
    if b <= a:
        return False, "y_max는 y_min보다 커야 합니다.", 0.0, 0.0
    return True, "", a, b


def _resolve_3d_xy_box(
    x_min: float | None,
    x_max: float | None,
    y_min: float | None,
    y_max: float | None,
) -> tuple[bool, str, float, float, float, float]:
    if all(v is None for v in (x_min, x_max, y_min, y_max)):
        return True, "", DEFAULT_X_MIN, DEFAULT_X_MAX, DEFAULT_Y_MIN, DEFAULT_Y_MAX
    if any(v is None for v in (x_min, x_max, y_min, y_max)):
        return (
            False,
            "3D: x_min,x_max,y_min,y_max를 모두 생략(각 축 [-10,10])하거나 모두 지정하세요.",
            0.0,
            0.0,
            0.0,
            0.0,
        )
    xm, xM, ym, yM = float(x_min), float(x_max), float(y_min), float(y_max)
    if xM <= xm or yM <= ym:
        return False, "x_max > x_min 이고 y_max > y_min 이어야 합니다.", 0.0, 0.0, 0.0, 0.0
    return True, "", xm, xM, ym, yM


def _running_inside_streamlit() -> bool:
    """streamlit run 으로 올라온 스크립트인지 판별 (python 파일 단독 실행과 구분)."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:
        try:
            from streamlit.runtime.scriptrunner_utils.script_run_context import (
                get_script_run_ctx,
            )
        except ImportError:
            return False
    try:
        return get_script_run_ctx() is not None
    except Exception:  # noqa: BLE001
        return False


def _st_image_png(data: bytes) -> None:
    """Streamlit 버전에 따라 use_container_width 지원 여부가 달라 호환 처리."""
    try:
        st.image(data, use_container_width=True)
    except TypeError:
        st.image(data)

X_SYM = Symbol("x")
Y_SYM = Symbol("y")

_SYM_FUNCS: dict[str, Any] = {
    "sin": sin,
    "cos": cos,
    "tan": tan,
    "exp": exp,
    "log": log,
    "ln": log,
    "sqrt": sqrt,
    "Abs": Abs,
    "abs": Abs,
    "pi": pi,
    "E": E,
}
_SYM_LOCAL_2D = {"x": X_SYM, **_SYM_FUNCS}
_SYM_LOCAL_3D = {"x": X_SYM, "y": Y_SYM, **_SYM_FUNCS}
_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)


def _trace(ctx: dict[str, Any], tool: str, detail: str) -> None:
    ctx.setdefault("tool_trace", []).append({"tool": tool, "detail": detail})


def safe_parse_expression_2d(raw: str) -> tuple[bool, str, Any]:
    """y=f(x). 변수는 x(및 내장 상수)만 허용."""
    s = (raw or "").strip()
    if not s:
        return False, "빈 수식입니다.", None
    s = s.replace("^", "**")
    try:
        expr = parse_expr(s, local_dict=dict(_SYM_LOCAL_2D), transformations=_TRANSFORMATIONS)
    except (SyntaxError, TypeError, ValueError) as e:
        return False, f"수식을 해석할 수 없습니다: {e}", None
    except Exception as e:  # noqa: BLE001
        return False, f"파싱 오류: {e}", None

    extra = expr.free_symbols - {X_SYM}
    if extra:
        return False, f"2D에서는 변수 x만 허용됩니다. 발견: {', '.join(sorted(str(v) for v in extra))}", None
    return True, str(expr), expr


def safe_parse_expression_3d(raw: str) -> tuple[bool, str, Any]:
    """z=f(x,y). 자유 변수는 x, y(및 상수)만 허용."""
    s = (raw or "").strip()
    if not s:
        return False, "빈 수식입니다.", None
    s = s.replace("^", "**")
    try:
        expr = parse_expr(s, local_dict=dict(_SYM_LOCAL_3D), transformations=_TRANSFORMATIONS)
    except (SyntaxError, TypeError, ValueError) as e:
        return False, f"수식을 해석할 수 없습니다: {e}", None
    except Exception as e:  # noqa: BLE001
        return False, f"파싱 오류: {e}", None

    extra = expr.free_symbols - {X_SYM, Y_SYM}
    if extra:
        return False, f"3D에서는 변수 x, y만 허용됩니다. 발견: {', '.join(sorted(str(v) for v in extra))}", None
    return True, str(expr), expr


def _normalize_dimension(dimension: str) -> str:
    d = (dimension or "2d").strip().lower()
    if d in ("3d", "3", "three", "surface"):
        return "3d"
    return "2d"


def build_tools(ctx: dict[str, Any]):
    """요청별 컨텍스트(그래프 바이트, 도구 로그)를 공유하는 도구 집합."""

    @tool
    def parse_math_expression(expression: str, dimension: str = "2d") -> str:
        """수식이 안전하게 해석되는지 검사합니다. dimension은 '2d'(y=f(x), 변수 x만) 또는 '3d'(z=f(x,y), 변수 x·y만). JSON 문자열을 반환합니다."""
        dim = _normalize_dimension(dimension)
        if dim == "3d":
            ok, msg, _expr = safe_parse_expression_3d(expression)
        else:
            ok, msg, _expr = safe_parse_expression_2d(expression)
        _trace(
            ctx,
            "parse_math_expression",
            json.dumps(
                {"expression": expression, "dimension": dim, "ok": ok},
                ensure_ascii=False,
            ),
        )
        if not ok:
            return json.dumps({"ok": False, "error": msg, "dimension": dim}, ensure_ascii=False)
        return json.dumps(
            {"ok": True, "normalized": msg, "dimension": dim},
            ensure_ascii=False,
        )

    @tool
    def plot_2d_function(
        expression: str,
        x_min: float | None = None,
        x_max: float | None = None,
        num_points: int = 400,
        y_min: float | None = None,
        y_max: float | None = None,
    ) -> str:
        """검증된 y=f(x)를 [x_min, x_max]에서 샘플링해 2D PNG를 만듭니다. num_points는 2~2000.
        x_min·x_max를 **둘 다 생략**하면 x∈[-10,10]. y_min·y_max를 **둘 다 생략**하면 보이는 y축을 [-10,10]으로 고정합니다.
        다른 구간을 쓰려면 x_min,x_max와(선택) y_min,y_max를 각각 쌍으로 지정하세요."""
        ok, msg, expr = safe_parse_expression_2d(expression)
        if not ok:
            _trace(ctx, "plot_2d_function", f"parse_fail: {msg}")
            return json.dumps({"ok": False, "error": msg}, ensure_ascii=False)

        ok_x, err_x, xa, xb = _resolve_2d_x_range(x_min, x_max)
        if not ok_x:
            _trace(ctx, "plot_2d_function", err_x)
            return json.dumps({"ok": False, "error": err_x}, ensure_ascii=False)

        ok_y, err_y, y_lo, y_hi = _resolve_2d_y_range(y_min, y_max)
        if not ok_y:
            _trace(ctx, "plot_2d_function", err_y)
            return json.dumps({"ok": False, "error": err_y}, ensure_ascii=False)

        n = int(num_points)
        n = max(2, min(n, 2000))
        xs = np.linspace(xa, xb, n, dtype=float)

        try:
            fn = lambdify(X_SYM, expr, modules=["numpy"])
            ys = fn(xs)
        except Exception as e:  # noqa: BLE001
            _trace(ctx, "plot_2d_function", f"lambdify_eval: {e}")
            return json.dumps({"ok": False, "error": f"수치 평가 실패: {e}"}, ensure_ascii=False)

        if np.isscalar(ys) or ys.shape == ():
            ys = np.full_like(xs, float(ys), dtype=float)
        ys = np.asarray(ys, dtype=float)
        if ys.shape != xs.shape:
            return json.dumps(
                {"ok": False, "error": "평가 결과 형태가 올바르지 않습니다."},
                ensure_ascii=False,
            )

        ys_clean = np.where(np.isfinite(ys), ys, np.nan)

        fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
        ax.plot(xs, ys_clean, color="#2563eb", linewidth=1.8)
        ax.set_xlim(xa, xb)
        ax.set_ylim(y_lo, y_hi)
        ax.axhline(0, color="#94a3b8", linewidth=0.8)
        ax.axvline(0, color="#94a3b8", linewidth=0.8)
        ax.set_title(f"y = {msg}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        ctx["figure_bytes"] = buf.getvalue()
        ctx["last_plot_dimension"] = "2d"
        domain: dict[str, Any] = {
            "x_min": xa,
            "x_max": xb,
            "y_min": y_lo,
            "y_max": y_hi,
            "num_points": n,
        }
        _trace(
            ctx,
            "plot_2d_function",
            json.dumps({"expression": msg, **domain}, ensure_ascii=False),
        )
        return json.dumps(
            {
                "ok": True,
                "normalized": msg,
                "dimension": "2d",
                "domain": domain,
                "message": "2D 그래프를 생성했습니다. 화면에 이미지가 표시됩니다.",
            },
            ensure_ascii=False,
        )

    _CURVE_COLORS = ("#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2")

    @tool
    def plot_2d_curves(
        expressions_json: str,
        x_min: float | None = None,
        x_max: float | None = None,
        num_points: int = 400,
        y_min: float | None = None,
        y_max: float | None = None,
    ) -> str:
        """여러 개의 y=f(x) 식을 **한 그림**에 겹쳐 그립니다. 타원곡선 y^2=f(x)처럼 ± 두 가지가 있으면 여기서 한 번에 그리세요.

        expressions_json: JSON **배열** 문자열. 각 원소는 x만 쓰는 sympy 식 문자열.
        예: y^2 = x^3 + 1 의 실수 가지 전체 → '["sqrt(x**3+1)", "-sqrt(x**3+1)"]'
        예: y^2 = x^3 - x + 1 → '["sqrt(x**3-x+1)", "-sqrt(x**3-x+1)"]' (실수 정의역에서만 선이 보임)

        곡선은 최대 6개까지. x·y 구간 생략 규칙은 plot_2d_function과 동일(기본 x,y∈[-10,10])."""
        try:
            raw_list = json.loads(expressions_json)
        except json.JSONDecodeError as e:
            return json.dumps(
                {"ok": False, "error": f"expressions_json이 올바른 JSON이 아닙니다: {e}"},
                ensure_ascii=False,
            )
        if not isinstance(raw_list, list):
            return json.dumps(
                {"ok": False, "error": "expressions_json은 문자열 배열의 JSON이어야 합니다."},
                ensure_ascii=False,
            )
        expr_strs = [str(s).strip() for s in raw_list if str(s).strip()]
        if not expr_strs:
            return json.dumps({"ok": False, "error": "식이 비어 있습니다."}, ensure_ascii=False)
        if len(expr_strs) > 6:
            return json.dumps(
                {"ok": False, "error": "한 번에 그릴 수 있는 곡선은 최대 6개입니다."},
                ensure_ascii=False,
            )

        ok_x, err_x, xa, xb = _resolve_2d_x_range(x_min, x_max)
        if not ok_x:
            return json.dumps({"ok": False, "error": err_x}, ensure_ascii=False)

        ok_y, err_y, y_lo, y_hi = _resolve_2d_y_range(y_min, y_max)
        if not ok_y:
            return json.dumps({"ok": False, "error": err_y}, ensure_ascii=False)

        n = int(num_points)
        n = max(2, min(n, 2000))
        xs = np.linspace(xa, xb, n, dtype=float)

        parsed: list[tuple[str, Any]] = []
        for s in expr_strs:
            ok, msg, expr = safe_parse_expression_2d(s)
            if not ok:
                _trace(ctx, "plot_2d_curves", f"parse_fail: {msg}")
                return json.dumps({"ok": False, "error": f"식 파싱 실패 ({s!r}): {msg}"}, ensure_ascii=False)
            parsed.append((msg, expr))

        fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=120)
        for i, (label, expr) in enumerate(parsed):
            try:
                fn = lambdify(X_SYM, expr, modules=["numpy"])
                ys = fn(xs)
            except Exception as e:  # noqa: BLE001
                _trace(ctx, "plot_2d_curves", f"lambdify_eval: {e}")
                return json.dumps(
                    {"ok": False, "error": f"수치 평가 실패 ({label}): {e}"},
                    ensure_ascii=False,
                )
            if np.isscalar(ys) or ys.shape == ():
                ys = np.full_like(xs, float(ys), dtype=float)
            ys = np.asarray(ys, dtype=float)
            if ys.shape != xs.shape:
                return json.dumps(
                    {"ok": False, "error": f"평가 결과 형태 오류: {label}"},
                    ensure_ascii=False,
                )
            ys_clean = np.where(np.isfinite(ys), ys, np.nan)
            color = _CURVE_COLORS[i % len(_CURVE_COLORS)]
            ax.plot(xs, ys_clean, color=color, linewidth=1.8, label=f"y = {label}"[:48])

        ax.set_xlim(xa, xb)
        ax.set_ylim(y_lo, y_hi)
        ax.axhline(0, color="#94a3b8", linewidth=0.8)
        ax.axvline(0, color="#94a3b8", linewidth=0.8)
        ax.set_title("2D — 여러 곡선" if len(parsed) > 1 else f"y = {parsed[0][0]}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.25)
        if len(parsed) > 1:
            ax.legend(loc="best", fontsize=8)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        ctx["figure_bytes"] = buf.getvalue()
        ctx["last_plot_dimension"] = "2d"
        normalized_all = [p[0] for p in parsed]
        domain: dict[str, Any] = {
            "x_min": xa,
            "x_max": xb,
            "y_min": y_lo,
            "y_max": y_hi,
            "num_points": n,
            "curves": normalized_all,
        }
        _trace(ctx, "plot_2d_curves", json.dumps(domain, ensure_ascii=False))
        return json.dumps(
            {
                "ok": True,
                "normalized": normalized_all,
                "dimension": "2d",
                "domain": domain,
                "message": f"{len(parsed)}개 곡선을 한 그래프에 그렸습니다.",
            },
            ensure_ascii=False,
        )

    @tool
    def plot_3d_function(
        expression: str,
        x_min: float | None = None,
        x_max: float | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
        grid_per_axis: int = 40,
    ) -> str:
        """단일 z=f(x,y) 면 하나만 그립니다(예: 구의 위쪽 반구만). **전체 구**처럼 ± 두 면이 필요하면 `plot_3d_surfaces`를 쓰세요.
        x·y 격자는 grid_per_axis(2~80). 네 경계 생략 시 x,y 각 [-10,10]."""
        ok, msg, expr = safe_parse_expression_3d(expression)
        if not ok:
            _trace(ctx, "plot_3d_function", f"parse_fail: {msg}")
            return json.dumps({"ok": False, "error": msg}, ensure_ascii=False)

        ok_b, err_b, x_min, x_max, y_min, y_max = _resolve_3d_xy_box(x_min, x_max, y_min, y_max)
        if not ok_b:
            _trace(ctx, "plot_3d_function", err_b)
            return json.dumps({"ok": False, "error": err_b}, ensure_ascii=False)

        g = int(grid_per_axis)
        g = max(2, min(g, 80))
        xs = np.linspace(float(x_min), float(x_max), g, dtype=float)
        ys = np.linspace(float(y_min), float(y_max), g, dtype=float)
        X, Y = np.meshgrid(xs, ys)

        try:
            fn = lambdify((X_SYM, Y_SYM), expr, modules=["numpy"])
            Z = fn(X, Y)
        except Exception as e:  # noqa: BLE001
            _trace(ctx, "plot_3d_function", f"lambdify_eval: {e}")
            return json.dumps({"ok": False, "error": f"수치 평가 실패: {e}"}, ensure_ascii=False)

        if np.isscalar(Z) or Z.shape == ():
            Z = np.full_like(X, float(Z), dtype=float)
        Z = np.asarray(Z, dtype=float)
        if Z.shape != X.shape:
            return json.dumps(
                {"ok": False, "error": "3D 평가 결과 형태가 올바르지 않습니다."},
                ensure_ascii=False,
            )
        Z = np.where(np.isfinite(Z), Z, np.nan)

        fig = plt.figure(figsize=(6.5, 5), dpi=120)
        ax3 = fig.add_subplot(111, projection="3d")
        surf = ax3.plot_surface(
            X,
            Y,
            Z,
            cmap="viridis",
            edgecolor="none",
            linewidth=0,
            antialiased=True,
            alpha=0.92,
        )
        ax3.set_xlabel("x")
        ax3.set_ylabel("y")
        ax3.set_zlabel("z")
        ax3.set_title(f"z = {msg}")
        fig.colorbar(surf, shrink=0.55, aspect=12, pad=0.08)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        ctx["figure_bytes"] = buf.getvalue()
        ctx["last_plot_dimension"] = "3d"
        _trace(
            ctx,
            "plot_3d_function",
            json.dumps(
                {
                    "expression": msg,
                    "x": [x_min, x_max],
                    "y": [y_min, y_max],
                    "grid": g,
                },
                ensure_ascii=False,
            ),
        )
        return json.dumps(
            {
                "ok": True,
                "normalized": msg,
                "dimension": "3d",
                "domain": {
                    "x_min": x_min,
                    "x_max": x_max,
                    "y_min": y_min,
                    "y_max": y_max,
                    "grid_per_axis": g,
                },
                "message": "3D 그래프를 생성했습니다. 화면에 이미지가 표시됩니다.",
            },
            ensure_ascii=False,
        )

    _3D_SURFACE_COLORS = ("#3b6fd9", "#d94a3b", "#2d9d5c", "#9333ea")

    @tool
    def plot_3d_surfaces(
        expressions_json: str,
        x_min: float | None = None,
        x_max: float | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
        grid_per_axis: int = 40,
        z_min: float | None = None,
        z_max: float | None = None,
    ) -> str:
        """여러 개의 z=f(x,y) 표면을 **한 3D 그림**에 겹칩니다. 구 x²+y²+z²=r² 는
        expressions_json='["sqrt(r**2-x**2-y**2)", "-sqrt(r**2-x**2-y**2)"]' 처럼 ± 두 면을 한 번에 넣으세요.
        (r는 숫자로, 예: r=3 → 9-x**2-y**2)

        x·y 구간 생략 규칙은 plot_3d_function과 동일. 구일 때는 x,y를 [-r,r]로 지정하는 것이 좋습니다.
        z_min,z_max를 둘 다 생략하면 모든 면의 유한 z값으로 z축 범위를 잡습니다. 둘 다 지정하면 그 범위로 고정합니다."""
        try:
            raw_list = json.loads(expressions_json)
        except json.JSONDecodeError as e:
            return json.dumps(
                {"ok": False, "error": f"expressions_json이 올바른 JSON이 아닙니다: {e}"},
                ensure_ascii=False,
            )
        if not isinstance(raw_list, list):
            return json.dumps(
                {"ok": False, "error": "expressions_json은 문자열 배열의 JSON이어야 합니다."},
                ensure_ascii=False,
            )
        expr_strs = [str(s).strip() for s in raw_list if str(s).strip()]
        if not expr_strs:
            return json.dumps({"ok": False, "error": "식이 비어 있습니다."}, ensure_ascii=False)
        if len(expr_strs) > 4:
            return json.dumps(
                {"ok": False, "error": "한 번에 그릴 3D 면은 최대 4개입니다."},
                ensure_ascii=False,
            )

        ok_b, err_b, xa, xb, ya, yb = _resolve_3d_xy_box(x_min, x_max, y_min, y_max)
        if not ok_b:
            _trace(ctx, "plot_3d_surfaces", err_b)
            return json.dumps({"ok": False, "error": err_b}, ensure_ascii=False)

        if (z_min is None) ^ (z_max is None):
            return json.dumps(
                {"ok": False, "error": "z_min과 z_max는 둘 다 생략하거나 둘 다 지정하세요."},
                ensure_ascii=False,
            )

        g = int(grid_per_axis)
        g = max(2, min(g, 80))
        xs = np.linspace(xa, xb, g, dtype=float)
        ys = np.linspace(ya, yb, g, dtype=float)
        X, Y = np.meshgrid(xs, ys)

        parsed: list[tuple[str, Any]] = []
        for s in expr_strs:
            ok, msg, expr = safe_parse_expression_3d(s)
            if not ok:
                _trace(ctx, "plot_3d_surfaces", f"parse_fail: {msg}")
                return json.dumps({"ok": False, "error": f"식 파싱 실패 ({s!r}): {msg}"}, ensure_ascii=False)
            parsed.append((msg, expr))

        fig = plt.figure(figsize=(7, 5.5), dpi=120)
        ax3 = fig.add_subplot(111, projection="3d")
        z_collect: list[float] = []

        for i, (label, expr) in enumerate(parsed):
            try:
                fn = lambdify((X_SYM, Y_SYM), expr, modules=["numpy"])
                Z = fn(X, Y)
            except Exception as e:  # noqa: BLE001
                _trace(ctx, "plot_3d_surfaces", f"lambdify_eval: {e}")
                return json.dumps(
                    {"ok": False, "error": f"수치 평가 실패 ({label}): {e}"},
                    ensure_ascii=False,
                )
            if np.isscalar(Z) or Z.shape == ():
                Z = np.full_like(X, float(Z), dtype=float)
            Z = np.asarray(Z, dtype=float)
            if Z.shape != X.shape:
                return json.dumps(
                    {"ok": False, "error": f"3D 평가 형태 오류: {label}"},
                    ensure_ascii=False,
                )
            Z = np.where(np.isfinite(Z), Z, np.nan)
            flat = Z[np.isfinite(Z)]
            if flat.size:
                z_collect.extend(flat.ravel().tolist())

            color = _3D_SURFACE_COLORS[i % len(_3D_SURFACE_COLORS)]
            stride = max(1, (g - 1) // 35)
            ax3.plot_surface(
                X,
                Y,
                Z,
                color=color,
                edgecolor="none",
                linewidth=0,
                antialiased=True,
                alpha=0.82,
                rstride=stride,
                cstride=stride,
            )

        ax3.set_xlabel("x")
        ax3.set_ylabel("y")
        ax3.set_zlabel("z")
        title = "3D — 여러 면" if len(parsed) > 1 else f"z = {parsed[0][0]}"
        ax3.set_title(title[:60])

        if z_min is not None and z_max is not None:
            z_lo, z_hi = float(z_min), float(z_max)
            if z_hi <= z_lo:
                return json.dumps({"ok": False, "error": "z_max는 z_min보다 커야 합니다."}, ensure_ascii=False)
            ax3.set_zlim(z_lo, z_hi)
        elif z_collect:
            z_lo, z_hi = min(z_collect), max(z_collect)
            pad = (z_hi - z_lo) * 0.06 + 1e-6
            ax3.set_zlim(z_lo - pad, z_hi + pad)

        # 데이터 축 스팬으로 박스 비율 맞춤(구가 한쪽으로 찌그러지지 않게)
        try:
            xlim = ax3.get_xlim3d()
            ylim = ax3.get_ylim3d()
            zlim = ax3.get_zlim3d()
            xr = xlim[1] - xlim[0]
            yr = ylim[1] - ylim[0]
            zr = zlim[1] - zlim[0]
            if xr > 0 and yr > 0 and zr > 0:
                ax3.set_box_aspect((xr, yr, zr))
        except Exception:  # noqa: BLE001
            pass

        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        ctx["figure_bytes"] = buf.getvalue()
        ctx["last_plot_dimension"] = "3d"
        normalized_all = [p[0] for p in parsed]
        domain: dict[str, Any] = {
            "x_min": xa,
            "x_max": xb,
            "y_min": ya,
            "y_max": yb,
            "grid_per_axis": g,
            "surfaces": normalized_all,
        }
        _trace(ctx, "plot_3d_surfaces", json.dumps(domain, ensure_ascii=False))
        return json.dumps(
            {
                "ok": True,
                "normalized": normalized_all,
                "dimension": "3d",
                "domain": domain,
                "message": f"{len(parsed)}개 표면을 한 3D 그래프에 그렸습니다.",
            },
            ensure_ascii=False,
        )

    return [
        parse_math_expression,
        plot_2d_function,
        plot_2d_curves,
        plot_3d_function,
        plot_3d_surfaces,
    ]


SYSTEM_PROMPT = """당신은 한국어로 응답하는 '수학 함수 그래프' 도우미입니다.

역할:
- 사용자가 자연어와 수식을 한 입력창에서 섞어 쓸 수 있습니다.
- **2D**: y=f(x) — 변수는 x만. **3D**: z=f(x,y) — 변수는 x와 y만.
- 그래프를 그리기 전에 `parse_math_expression`으로 수식을 검증합니다. 인자 `dimension`은 '2d' 또는 '3d'입니다.
- 해석이 실패하거나 정보가 부족하면 짧게 재질문하거나 수정 예시를 제안합니다.
- 사용자가 x·y 구간을 말하지 않으면 **도구가 자동으로** x∈[-10,10], 보이는 y∈[-10,10](2D) / x,y∈[-10,10](3D 샘플 격자)을 씁니다. 구간을 생략하고 호출해도 되며, 답변에 사용한 범위를 짧게 알려 주세요.
- 2D **한 곡선**: `plot_2d_function(expression, x_min=None, x_max=None, num_points=400, y_min=None, y_max=None)` — 구간을 모두 생략하면 위 기본값. 사용자가 범위를 지정하면 해당 x_min,x_max 및(선택) y_min,y_max를 넘깁니다.
- **y^2 = f(x)** 는 `plot_2d_curves`로 `sqrt`/`−sqrt` 배열을 한 번에. 구간 생략 시에도 동일한 x·y 기본 [-10,10].
- 3D **한 면**만: `plot_3d_function(...)`.
- **구 x²+y²+z²=r²** 또는 **± 두 z=f(x,y)** 가 필요하면 반드시 `plot_3d_surfaces`로 한 번에 그리세요.
  예: 반지름 3 → expressions_json='["sqrt(9-x**2-y**2)", "-sqrt(9-x**2-y**2)"]' , x,y는 가능하면 [-3,3]처럼 반지름에 맞게 지정(생략 시 [-10,10]이라 원 밖은 nan).
- `plot_3d_surfaces(expressions_json, x_min=..., x_max=..., y_min=..., y_max=..., grid_per_axis=40, z_min=None, z_max=None)` — z 범위 생략 시 모든 면의 유한 z로 z축 자동.

제약:
- 허용 함수: sin, cos, tan, exp, log/ln, sqrt, Abs, pi, E 등 (sympy 화이트리스트).
- 악의적·비수학 요청은 정중히 거절합니다.

도구 JSON의 `ok`/`error`를 확인하고, 사용자에게는 자연스러운 한국어로만 설명합니다."""


class MathGraphAssistant:
    """대화 히스토리 + 마지막 그래프 바이트를 유지하는 ReAct 에이전트."""

    def __init__(self, recursion_limit: int = 40):
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY를 .env에 설정하세요.")
        self.plot_ctx: dict[str, Any] = {
            "figure_bytes": None,
            "tool_trace": [],
            "last_plot_dimension": None,
        }
        tools = build_tools(self.plot_ctx)
        llm = ChatOpenAI(model="gpt-5-mini")
        self.agent = create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)
        self.history: list = []
        self.recursion_limit = recursion_limit

    def chat(self, user_input: str) -> str:
        self.history.append(HumanMessage(content=user_input))
        result = self.agent.invoke(
            {"messages": self.history},
            config={"recursion_limit": self.recursion_limit},
        )
        ai_message = result["messages"][-1]
        self.history.append(ai_message)
        return (ai_message.content or "").strip() or "(응답 없음)"

    def clear(self) -> None:
        self.history.clear()
        self.plot_ctx["figure_bytes"] = None
        self.plot_ctx["tool_trace"] = []
        self.plot_ctx["last_plot_dimension"] = None


def run_streamlit() -> None:
    st.set_page_config(page_title="함수 그래프 2D·3D", page_icon="📈")
    st.title("📈 수식 → 그래프 (ReAct · 2D·3D)")
    st.caption("seed.yaml PRD v1.2 · LangGraph create_react_agent · sympy 안전 파싱")

    if "math_bot" not in st.session_state:
        try:
            st.session_state.math_bot = MathGraphAssistant()
        except RuntimeError as e:
            st.error(str(e))
            st.stop()

    bot: MathGraphAssistant = st.session_state.math_bot

    with st.sidebar:
        if st.button("대화 초기화"):
            bot.clear()
            st.session_state.pop("math_bot", None)
            st.rerun()
        st.markdown("**도구**")
        st.markdown("- `parse_math_expression` — 2d/3d 검증")
        st.markdown("- `plot_2d_function` — 단일 y=f(x)")
        st.markdown("- `plot_2d_curves` — ±√ 등 여러 곡선 한 화면 (JSON 배열)")
        st.markdown("- `plot_3d_function` — 단일 면 z=f(x,y)")
        st.markdown("- `plot_3d_surfaces` — 구 등 ±여러 면 (JSON 배열)")
        st.caption("구간 생략 시: x·y 샘플/표시 기본 [-10, 10]")

    for msg in bot.history:
        if msg.type == "human":
            with st.chat_message("user"):
                st.markdown(msg.content)
        elif msg.type == "ai":
            with st.chat_message("assistant"):
                text = (msg.content or "").strip()
                if text:
                    st.markdown(text)

    if bot.plot_ctx.get("figure_bytes"):
        dim = bot.plot_ctx.get("last_plot_dimension") or "2d"
        st.subheader("그래프" + (" (3D)" if dim == "3d" else " (2D)"))
        _st_image_png(bot.plot_ctx["figure_bytes"])

    if prompt := st.chat_input("예: sin(x) -2..2 / 3D로 x^2+y^2 …"):
        with st.spinner("에이전트 실행 중…"):
            bot.chat(prompt)
        # 같은 실행 주기에서는 위쪽 히스토리/그래프가 이미 그려진 뒤에 chat()이 돌아가므로,
        # 처리 직후 한 번 rerun 해야 이번 턴의 메시지·그래프가 바로 보인다.
        st.rerun()


if __name__ == "__main__":
    if _running_inside_streamlit():
        run_streamlit()
    else:
        import subprocess
        import sys

        script_path = os.path.abspath(__file__)
        # python streamlit_math_graph_app.py → streamlit run ... (브라우저에서 정상 동작)
        raise SystemExit(
            subprocess.run(
                [sys.executable, "-m", "streamlit", "run", script_path, *sys.argv[1:]],
                check=False,
            ).returncode
        )
