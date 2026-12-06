from pydantic import BaseModel, Field

try:
    from common.onedata_models import OneDataSecretsModel, RunIdInputMixin
except ModuleNotFoundError:
    from pieces.common.onedata_models import OneDataSecretsModel, RunIdInputMixin



class InputModel(RunIdInputMixin):
    connectors_dir: str = Field(
        default="",
        description="Directory with SoMES connector files (created with demos if empty/missing)",
    )
    scenario_yaml: str = Field(
        default="",
        description=(
            "Optional SoMES scenario.yaml. When set, site.latitude/longitude override "
            "the manual latitude/longitude fields."
        ),
    )
    weather_api_enabled: bool = Field(
        default=False, description="Pull live irradiance/temperature forecast from Open-Meteo"
    )
    latitude: float = Field(
        default=48.148,
        description="Fallback site latitude if scenario_yaml has no site.latitude",
    )
    longitude: float = Field(
        default=17.107,
        description="Fallback site longitude if scenario_yaml has no site.longitude",
    )
    forecast_days: int = Field(default=2, description="Weather forecast horizon in days")
    prices_api_enabled: bool = Field(
        default=False, description="Pull day-ahead spot prices from the OKTE ISOT public API"
    )
    prices_lookback_days: int = Field(
        default=30, description="How many past days of OKTE prices to pull together with D+1"
    )
    weather_url: str = Field(default="", description="Optional CSV endpoint overriding the weather provider")
    prices_url: str = Field(default="", description="Optional CSV endpoint overriding the price provider")
    pv_production_url: str = Field(default="", description="Optional CSV endpoint with measured PV production")
    bess_telemetry_url: str = Field(default="", description="Optional CSV endpoint with BESS telemetry")
    allow_demo_fallback: bool = Field(
        default=False,
        description=(
            "If True, missing connector data is replaced by synthetic demo fixtures (tests and demos only). "
            "Default False (OI-20): the piece fails instead of planning on invented data"
        ),
    )


class SecretsModel(OneDataSecretsModel):
    pass


class OutputModel(BaseModel):
    run_id: str = Field(default="", description="OneData run folder id")
    message: str
    connectors_manifest_json: str
    weather_forecast_csv: str
    pv_production_csv: str
    bess_telemetry_csv: str
    prices_csv: str = ""
    grid_constraints_json: str
    flexible_loads_json: str
    data_quality_report_json: str = ""
    data_quality_indicators_csv: str = ""
    missing_data_report_csv: str = ""
    live_sources_used: int = 0
