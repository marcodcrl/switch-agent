from typing import Dict, Any, Optional

def map_api_profile_to_survey(user_profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Mappa le chiavi dell'API (semplificate) alle domande lunghe del sondaggio
    richieste dal SurveyPreprocessor.
    """
    survey_mapped = user_profile.copy()
    
    mapping = {
        'age': 'Age',
        'gender': 'Gender',
        'diet': 'Do you follow a specific diet? (you can select more than one option) ',
        'health_conditions': 'Do you have one or more of the following health conditions? (you can select more than one option)',
        'willing_to_change': 'Would you be willing to change your diet for environmental reasons?',
        'physical_activity': 'How would you describe your physical activity? ',
        'alcohol_consumption': 'How would you describe your alcohol consumption? ',
        'sleep': 'How would you describe your sleep? ',
        'stress_level': 'How would you describe your stress level? ',
        'smoke': 'Do you smoke?'
    }
    
    for api_key, survey_key in mapping.items():
        if api_key in user_profile and survey_key not in survey_mapped:
            survey_mapped[survey_key] = user_profile[api_key]
    
    # Gestione speciale per servings
    if 'servings_per_week' in user_profile:
        # Avoid nested dict if it's already flat in survey_mapped? 
        # The original code did: survey_mapped.update(user_profile['servings_per_week'])
        servings = user_profile['servings_per_week']
        if isinstance(servings, dict):
            survey_mapped.update(servings)
            
    return survey_mapped
