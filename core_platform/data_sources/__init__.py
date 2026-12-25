"""Pluggable market data source adapters (free public feeds, Tushare, HTTP API, CSV, MCP)."""
from .akshare_source import AkShareDataSource
from .baostock_source import BaoStockDataSource
from .base import (
    STANDARD_COLUMNS,
    BaseMarketDataSource,
    DataIntegrityValidator,
    DataSourceRegistry,
    normalize_code,
)
from .csv_source import CSVDataSource
from .http_api_source import GenericHTTPDataSource
from .mcp_source import MCPFinanceDataSource
from .snapshot_manager import SnapshotManager
from .tencent_em_source import TencentEastMoneyDataSource
from .tushare_source import TushareProDataSource
from .yahoo_source import YahooFinanceDataSource


def build_default_registry() -> DataSourceRegistry:
    reg = DataSourceRegistry()
    reg.register("tencent_em", TencentEastMoneyDataSource)
    reg.register("akshare", AkShareDataSource)
    reg.register("baostock", BaoStockDataSource)
    reg.register("csv", CSVDataSource)
    reg.register("tushare", TushareProDataSource)
    reg.register("http_api", GenericHTTPDataSource)
    reg.register("mcp", MCPFinanceDataSource)
    reg.register("yahoo", YahooFinanceDataSource)
    return reg


__all__ = [
    "STANDARD_COLUMNS",
    "BaseMarketDataSource",
    "DataIntegrityValidator",
    "DataSourceRegistry",
    "normalize_code",
    "TencentEastMoneyDataSource",
    "AkShareDataSource",
    "BaoStockDataSource",
    "CSVDataSource",
    "TushareProDataSource",
    "GenericHTTPDataSource",
    "MCPFinanceDataSource",
    "YahooFinanceDataSource",
    "SnapshotManager",
    "build_default_registry",
]
