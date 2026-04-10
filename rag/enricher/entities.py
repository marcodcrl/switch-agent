import json
from dataclasses import dataclass, asdict
from typing import Dict, Optional

@dataclass
class ClusterInsights:
    """Insights dal clustering"""
    cluster_id: int
    cluster_size: int
    dominant_features: Dict[str, float]  # top 5 feature medie del cluster
    dietary_pattern: str  # descrizione interpretativa


@dataclass
class UserContext:
    """Contesto utente completo per il prompt"""
    user_id: str
    predicted_cluster: int
    cluster_confidence: float  # probabilità del cluster predetto
    
    # Profilo base
    age: Optional[int] = None
    diet_type: Optional[str] = None
    health_conditions: Optional[str] = None
    willing_to_change: Optional[str] = None
    
    # Scores
    local_score: int = 0
    ultra_processed_score: int = 0
    
    # Top features che influenzano la predizione
    top_predictive_features: Optional[Dict[str, float]] = None
    
    # Insights del cluster
    cluster_insights: Optional[ClusterInsights] = None
    
    def to_prompt_string(self) -> str:
        """Converte in stringa leggibile per il prompt"""
        parts = [
            f"🔍 USER CONTEXT (Cluster {self.predicted_cluster}, confidence: {self.cluster_confidence:.2%})",
            ""
        ]
        
        # Profilo demografico
        if self.age:
            parts.append(f"• Age: {self.age}")
        if self.diet_type and self.diet_type != 'N/A':
            parts.append(f"• Diet: {self.diet_type}")
        if self.health_conditions and self.health_conditions != 'N/A':
            parts.append(f"• Health: {self.health_conditions}")
        
        # Scores nutrizionali
        parts.append(f"• Local food score: {self.local_score}/100")
        parts.append(f"• Ultra-processed score: {self.ultra_processed_score}/100")
        
        # Top features predittive
        if self.top_predictive_features:
            parts.append("\n📊 Key dietary patterns:")
            for feat, val in list(self.top_predictive_features.items())[:3]:
                parts.append(f"  - {feat}: {val:.1f}")
        
        # Insights cluster
        if self.cluster_insights:
            parts.append(f"\n💡 Dietary profile: {self.cluster_insights.dietary_pattern}")
        
        return "\n".join(parts)
    
    def to_json(self) -> str:
        """Serializza in JSON"""
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)
