import json
import pandas as pd
from typing import Dict, List, Any
import sys
import os

# Aggiunge il path della repo translations per l'import
sys.path.append(os.path.join(os.getcwd(), "switch-survey-translations"))

try:
    from switch_survey_translations.preprocess_data import preprocess_record
except ImportError:
    # Fallback se non ancora installato come pacchetto o path errato
    # Cerchiamo di importare direttamente dal file
    import sys
    sys.path.append("switch-survey-translations")
    from preprocess_data import preprocess_record

class SurveyPreprocessor:
    """
    Gestisce la mappatura dei risultati grezzi del sondaggio in feature ML.
    Utilizza la logica condivisa dalla repo switch-survey-translations.
    """
    
    def __init__(self, spec_path: str):
        with open(spec_path, 'r', encoding="utf-8") as f:
            self.spec = json.load(f)

    def preprocess(self, raw_data: Dict[str, Any], feature_names: List[str]) -> pd.DataFrame:
        """
        Trasforma dati grezzi in un DataFrame con le feature richieste dal modello.
        Utilizza la funzione condivisa preprocess_record.
        """
        # Utilizziamo la funzione modulare dal repository translations
        return preprocess_record(raw_data, self.spec, feature_names)
