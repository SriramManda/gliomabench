"""gliomabench: Multi-omics glioma biomarker discovery and statistical benchmark."""

__version__ = "1.0.0"

from gliomabench.config import BenchmarkConfig, load_config
from gliomabench.data.cohort import GliomaCohort

__all__ = ["BenchmarkConfig", "GliomaCohort", "load_config", "__version__"]
