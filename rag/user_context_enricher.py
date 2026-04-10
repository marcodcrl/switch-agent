"""
Sistema di arricchimento contesto utente tramite Random Forest
Versione aggiornata: rifattorizzata in rag.enricher
"""

from rag.enricher import (
    UserContextEnricher,
    UserContext,
    ClusterInsights,
    SurveyPreprocessor,
    generate_cluster_profiles
)

# Questo file è mantenuto per compatibilità all'indietro
__all__ = [
    "UserContextEnricher",
    "UserContext",
    "ClusterInsights",
    "SurveyPreprocessor",
    "generate_cluster_profiles"
]