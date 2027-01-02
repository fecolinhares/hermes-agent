"""Interactive picker rows, including custom endpoints, provider aliases and model caps."""

import pytest
from hermes_cli import model_switch
import hermes_cli.models as models_mod
from hermes_cli import model_switch_providers


@pytest.fixture(autouse=True)
def _disable_live_custom_provider_model_probe(monkeypatch):
    """Keep custom-provider picker fixtures independent of local model servers."""
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *_a, **_kw: None)


def test_current_custom_endpoint_passthrough_marks_current_row(monkeypatch):
    """Interactive picker should preserve current custom endpoint semantics."""
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("agent.models_dev.PROVIDER_TO_MODELS_DEV", {})
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    monkeypatch.setattr("hermes_cli.models.fetch_openrouter_models",
                        lambda *a, **kw: [])

    result = model_switch_providers.list_picker_providers(
        current_provider="custom:ollama",
        current_base_url="http://localhost:11434/v1",
        current_model="glm-5.1",
        user_providers={},
        custom_providers=[
            {
                "name": "Ollama — GLM 5.1",
                "base_url": "http://localhost:11434/v1",
                "api_key": "ollama",
                "model": "glm-5.1",
                "discover_models": False,
            },
            {
                "name": "Ollama — Qwen3",
                "base_url": "http://localhost:11434/v1",
                "api_key": "ollama",
                "model": "qwen3",
                "discover_models": False,
            },
        ],
        max_models=50,
    )

    custom_rows = [p for p in result if p.get("is_user_defined")]
    assert len(custom_rows) == 1
    row = custom_rows[0]
    assert row["slug"] == "custom:ollama"
    assert row["is_current"] is True
    assert row["models"] == ["glm-5.1", "qwen3"]



# ---------------------------------------------------------------------------
# list_authenticated_providers: alias/canonical de-dup for Kimi (#49439)
# ---------------------------------------------------------------------------
#
# A single Kimi credential used to surface TWO picker rows: the alias slug
# "kimi" (emitted by the PROVIDER_TO_MODELS_DEV pass) plus its canonical
# "kimi-coding" (re-emitted by the CANONICAL_PROVIDERS cross-check pass),
# both backed by the same kimi-for-coding models.dev provider. The picker
# must list each authenticated credential exactly once, under the CANONICAL
# slug ("kimi-coding") — matching list_authenticated_providers' other alias
# rows and the overlay slug-resolution contract (see
# test_overlay_slug_resolution.py).


def _stub_kimi_discovery(monkeypatch, *, canonical):
    """Isolate list_authenticated_providers to the Kimi alias family.

    Restricts the models.dev map / catalog / overlays / canonical list to
    just the Kimi entries and stubs the model-id fetch so discovery stays
    offline and deterministic. ``canonical`` is the CANONICAL_PROVIDERS list
    the 2b cross-check pass should iterate.
    """
    import agent.models_dev as md
    import hermes_cli.models as hm
    import hermes_cli.models_catalog_static as hermes_cli_models_catalog_static
    from hermes_cli import models_catalog_static

    kimi_map = {
        "kimi": "kimi-for-coding",
        "kimi-coding": "kimi-for-coding",
        "moonshot": "kimi-for-coding",
        "kimi-coding-cn": "kimi-for-coding",
    }
    monkeypatch.setattr(md, "PROVIDER_TO_MODELS_DEV", kimi_map)
    monkeypatch.setattr(
        md, "fetch_models_dev",
        lambda *a, **k: {
            "kimi-for-coding": {"name": "Kimi For Coding", "env": ["KIMI_API_KEY"]},
        },
    )

    class _PInfo:
        name = "Kimi For Coding"

    monkeypatch.setattr(md, "get_provider_info", lambda _pid: _PInfo())
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    monkeypatch.setattr(hm, "CANONICAL_PROVIDERS", canonical)
    monkeypatch.setattr(hermes_cli_models_catalog_static, "CANONICAL_PROVIDERS", canonical)
    monkeypatch.setattr(hm, "cached_provider_model_ids",
                        lambda *a, **k: ["kimi-k2.6", "kimi-k2.5"])
    monkeypatch.setattr(hm, "clear_provider_models_cache", lambda *a, **k: None)


def test_single_kimi_credential_yields_one_canonical_row(monkeypatch):
    """One Kimi key yields a single row under the canonical 'kimi-coding' slug."""
    import hermes_cli.models as hm
    from hermes_cli import models_catalog_static

    _stub_kimi_discovery(
        monkeypatch,
        canonical=[models_catalog_static.ProviderEntry("kimi-coding", "Kimi / Kimi Coding Plan", "desc")],
    )
    monkeypatch.setenv("KIMI_API_KEY", "sk-test-kimi")

    rows = model_switch.list_authenticated_providers(max_models=10)
    slugs = [r["slug"] for r in rows]

    # Exactly one Kimi / kimi-for-coding-backed row, under the canonical slug —
    # not both the alias ("kimi") and its canonical ("kimi-coding").
    kimi_rows = [s for s in slugs if s in {"kimi", "kimi-coding"}]
    assert kimi_rows == ["kimi-coding"], (
        f"expected a single canonical Kimi row, got: {slugs}"
    )
    assert slugs.count("kimi-coding") == 1
    assert "kimi" not in slugs


def test_distinct_kimi_china_credential_still_listed(monkeypatch):
    """A separate China (kimi-coding-cn) credential remains its own row.

    Negative-control guard: the de-dup must collapse only the alias/canonical
    pair that share a credential, not legitimately distinct providers.
    """
    import hermes_cli.models as hm
    from hermes_cli import models_catalog_static

    _stub_kimi_discovery(
        monkeypatch,
        canonical=[
            models_catalog_static.ProviderEntry("kimi-coding", "Kimi / Kimi Coding Plan", "desc"),
            models_catalog_static.ProviderEntry("kimi-coding-cn", "Kimi / Moonshot (China)", "desc"),
        ],
    )
    monkeypatch.setenv("KIMI_API_KEY", "sk-test-kimi")
    monkeypatch.setenv("KIMI_CN_API_KEY", "sk-test-kimi-cn")

    rows = model_switch.list_authenticated_providers(max_models=10)
    slugs = [r["slug"] for r in rows]

    assert "kimi-coding" in slugs       # canonical global row
    assert slugs.count("kimi-coding") == 1
    assert "kimi" not in slugs          # alias collapsed into the canonical row
    assert "kimi-coding-cn" in slugs    # distinct China endpoint preserved


def test_non_blocking_listing_opens_no_socket(monkeypatch, tmp_path):
    """#74003: ``non_blocking_catalogs=True`` must not run a single live catalog probe in the calling
    thread — not the per-provider ``/models`` prefetch and not OpenRouter's curated-catalog GET —
    even with several credentialed providers and an empty on-disk cache."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "GROQ_API_KEY",
                "MISTRAL_API_KEY", "XAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(key, "dummy")
    (tmp_path / "provider_models_cache.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **k: {})

    live: list[str] = []

    def _live_probe(*args, **kwargs):
        live.append((args, kwargs))
        return []

    monkeypatch.setattr(models_mod, "provider_model_ids", _live_probe)
    monkeypatch.setattr(models_mod, "fetch_api_models", _live_probe)
    monkeypatch.setattr(models_mod, "_fetch_live_catalog_index", _live_probe)
    monkeypatch.setattr(models_mod, "_spawn_swr_refresh", lambda *a, **k: None)  # background warm is not "live"

    rows = model_switch_providers.list_picker_providers(
        max_models=50, include_moa=True, current_provider="openrouter", user_providers={},
        custom_providers=[], excluded_providers=[], non_blocking_catalogs=True)

    assert live == [], f"cache-only listing ran live probes in the request path: {live}"
    assert any(r.get("slug") == "openrouter" and r.get("models") for r in rows), "OpenRouter row lost its curated snapshot"


def test_curated_openrouter_row_keeps_free_tail_past_max_models(monkeypatch):
    """The OpenRouter row is already curated; its bottom "Free tier" block must survive the picker cap
    while an ordinary provider row stays capped."""
    curated = [(f"vendor/model-{i}", "") for i in range(55)] + [("stealth/free-model", "free, stealth model")]
    other = [f"other-{i}" for i in range(60)]
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    providers = {slug: {"env": [f"{slug.upper()}_API_KEY"]} for slug in ("openrouter", "deepseek")}
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **kw: providers)
    monkeypatch.setattr(models_mod, "cached_provider_model_ids", lambda *a, **kw: other)
    monkeypatch.setattr(models_mod, "fetch_openrouter_models", lambda **_: curated)

    rows = {r["slug"]: r for r in model_switch_providers.list_picker_providers(
        max_models=50, non_blocking_catalogs=True)}

    assert rows["openrouter"]["models"] == [mid for mid, _ in curated]
    assert len(rows["deepseek"]["models"]) == 50


def test_cap_models_keeps_curated_ids_within_the_cap(monkeypatch):
    """#117904: a capped row keeps the provider's curated ids even when the live list buries them."""
    live = [f"vendor/model-{index}" for index in range(6)]
    curated = [live[5], live[3]]
    build = model_switch_providers._PickerBuild(
        current_provider="",
        current_base_url="",
        current_model="",
        max_models=4,
        for_picker=True,
        force_fresh_nous_tier=False,
        probe_custom_providers=False,
        probe_current_custom_provider=False,
        refresh=False,
        excluded=set(),
        curated={"nvidia": curated},
    )
    monkeypatch.setattr(build, "record_builtin_endpoint", lambda _slug: None)

    build.add_builtin_row("nvidia", "NVIDIA NIM", False, live, "canonical")

    assert build.results[0]["models"] == [live[5], live[3], live[0], live[1]]
    assert build.results[0]["total_models"] == len(live)


def test_cap_models_deduplicates_curated_ids_in_order():
    """A repeated curated id takes one capped slot and keeps its priority order."""
    assert model_switch_providers._cap_models(
        ["model-a", "model-b", "model-c"], 3, "provider", ["model-b", "model-b", "model-a"],
    ) == ["model-b", "model-a", "model-c"]


def test_cap_models_ignores_curated_ids_outside_the_row():
    """Curated ids the catalog no longer offers neither lead nor consume cap slots."""
    assert model_switch_providers._cap_models(
        ["model-a", "model-b"], 2, "provider", ["elsewhere/model", "model-b"],
    ) == ["model-b", "model-a"]


def test_cap_models_zero_stays_slug_only_with_curated_ids():
    assert model_switch_providers._cap_models(["model-a"], 0, "provider", ["model-a"]) == []


def test_cap_models_uncapped_provider_keeps_curated_priority_tail():
    """Rows in _UNCAPPED_PICKER_PROVIDERS are returned whole, curated ids reordering nothing."""
    assert model_switch_providers._cap_models(
        ["model-a", "model-b"], 1, "openrouter", ["model-b"],
    ) == ["model-a", "model-b"]


def test_cap_models_keeps_configured_models_ahead_of_the_curated_head(monkeypatch):
    """A providers.<builtin>.models prefix keeps its place in front when the row is capped (#117904)."""
    live = ["vendor/model-0", "vendor/model-1", "vendor/model-2", "vendor/model-3"]
    curated = ["vendor/model-3"]
    build = model_switch_providers._PickerBuild(
        current_provider="",
        current_base_url="",
        current_model="",
        max_models=2,
        for_picker=True,
        force_fresh_nous_tier=False,
        probe_custom_providers=False,
        probe_current_custom_provider=False,
        refresh=False,
        excluded=set(),
        curated={"nvidia": curated},
    )
    monkeypatch.setattr(build, "record_builtin_endpoint", lambda _slug: None)

    build.add_builtin_row(
        "nvidia", "NVIDIA NIM", False, ["my-custom-model", *live], "built-in",
        priority_ids=["my-custom-model", *curated],
    )

    assert build.results[0]["models"] == ["my-custom-model", "vendor/model-3"]
