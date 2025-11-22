import sys
import time
import numpy as np
from typing import List, Dict, Optional, Tuple, Any, Set
from enum import Enum

class Action(Enum):
    ADD_NO_CONCEPT = "add_no_concept"
    ADD_ONE_CONCEPT = "add_one_concept"
    ADD_MULTIPLE_CONCEPTS = "add_multiple_concepts"
    USE_RECOMMENDATION = "use_recommendation"
    RECOMBINATION = "recombination"

class ConceptUsage:
    """Tracks usage statistics for a concept in open-ended evolution"""
    def __init__(self, is_original: bool = False):
        self.unsuccessful_uses = 0
        self.total_uses = 0
        self.is_original = is_original
        self.is_expired = False
    
    def update_usage(self, improved_fitness: bool = False):
        self.total_uses += 1
        if not improved_fitness:
            self.unsuccessful_uses += 1
        else:
            # Reset unsuccessful uses counter when novelty improves
            self.unsuccessful_uses = 0
    
    def mark_as_expired(self):
        self.is_expired = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "unsuccessful_uses": self.unsuccessful_uses,
            "total_uses": self.total_uses,
            "is_original": self.is_original,
            "is_expired": self.is_expired
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ConceptUsage':
        usage = cls(is_original=data.get("is_original", False))
        usage.unsuccessful_uses = data.get("unsuccessful_uses", 0)
        usage.total_uses = data.get("total_uses", 0)
        usage.is_expired = data.get("is_expired", False)
        return usage

class NoveltyPool:
    """Manages the pool of concepts for open-ended evolution"""
    def __init__(self, initial_concepts: List[str], max_unsuccessful_uses: int = 3):
        self.concepts = set(initial_concepts)
        self.all_concepts = set(initial_concepts)
        self.expired_concepts = set()
        self.original_concepts = list(initial_concepts)
        self.concept_history = []
        self.action_history = []
        self.max_unsuccessful_uses = max_unsuccessful_uses

        self.concept_usage = {}
        for concept in initial_concepts:
            # Original concepts never expire
            self.concept_usage[concept] = ConceptUsage(is_original=True)
    
    def add_no_concept(self, generation: int) -> None:
        self.concept_history.append((generation, Action.ADD_NO_CONCEPT, []))
        self.action_history.append((generation, Action.ADD_NO_CONCEPT))
    
    def add_concept(self, concept: str, generation: int) -> None:
        self.concepts.add(concept)
        self.all_concepts.add(concept)
        self.concept_usage[concept] = ConceptUsage(is_original=False)
        self.concept_history.append((generation, Action.ADD_ONE_CONCEPT, [concept]))
        self.action_history.append((generation, Action.ADD_ONE_CONCEPT))
    
    def add_multiple_concepts(self, new_concepts: List[str], generation: int) -> None:
        for concept in new_concepts:
            self.concepts.add(concept)
            self.all_concepts.add(concept)
            self.concept_usage[concept] = ConceptUsage(is_original=False)
        
        self.concept_history.append((generation, Action.ADD_MULTIPLE_CONCEPTS, new_concepts))
        self.action_history.append((generation, Action.ADD_MULTIPLE_CONCEPTS))
    
    def use_recommendation(self, recommended_concepts: List[str], generation: int) -> None:
        for concept in recommended_concepts:
            self.concepts.add(concept)
            self.all_concepts.add(concept)
            self.concept_usage[concept] = ConceptUsage(is_original=False)
        
        self.concept_history.append((generation, Action.USE_RECOMMENDATION, recommended_concepts))
        self.action_history.append((generation, Action.USE_RECOMMENDATION))
    
    def recombine_concepts(self, concepts: List[str], generation: int, improved_fitness: bool = False) -> None:
        self.concept_history.append((generation, Action.RECOMBINATION, concepts))

        for concept in concepts:
            if concept in self.concept_usage:
                self.concept_usage[concept].update_usage(improved_fitness)
    
    def check_concept_expiry(self) -> List[str]:
        """Check if any concepts should expire and remove them from the active pool"""
        newly_expired = []

        for concept, usage in self.concept_usage.items():
            # Original concepts never expire
            if usage.is_original:
                continue

            if usage.is_expired:
                continue

            if usage.unsuccessful_uses >= self.max_unsuccessful_uses:
                usage.mark_as_expired()
                if concept in self.concepts:
                    self.concepts.remove(concept)
                    self.expired_concepts.add(concept)
                    newly_expired.append(concept)
        
        return newly_expired
    
    def get_concepts(self) -> List[str]:
        return list(self.concepts)

    def get_all_concepts(self) -> List[str]:
        return list(self.all_concepts)

    def get_expired_concepts(self) -> List[str]:
        return list(self.expired_concepts)

    def get_original_concepts(self) -> List[str]:
        return self.original_concepts

    def is_original_concept(self, concept: str) -> bool:
        return concept in self.concept_usage and self.concept_usage[concept].is_original

    def is_expired_concept(self, concept: str) -> bool:
        return concept in self.expired_concepts

    def get_history(self) -> List[Tuple[int, Action, List[str]]]:
        return self.concept_history

    def get_action_history(self) -> List[Tuple[int, Action]]:
        return self.action_history

    def get_last_action(self) -> Optional[Tuple[int, Action]]:
        return self.action_history[-1] if self.action_history else None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert NoveltyPool to a dictionary for serialization"""
        concept_history_serializable = [(g, action.value, list(c)) for g, action, c in self.concept_history]
        action_history_serializable = [(g, action.value) for g, action in self.action_history]
        
        return {
            "concepts": list(self.concepts),
            "all_concepts": list(self.all_concepts),
            "expired_concepts": list(self.expired_concepts),
            "original_concepts": self.original_concepts,
            "concept_history": concept_history_serializable,
            "action_history": action_history_serializable,
            "max_unsuccessful_uses": self.max_unsuccessful_uses,
            "concept_usage": {k: v.to_dict() for k, v in self.concept_usage.items()}
        }
    
    def from_dict(self, data: Dict[str, Any]) -> None:
        """Load NoveltyPool state from a dictionary"""
        self.concepts = set(data["concepts"])
        self.all_concepts = set(data["all_concepts"])
        self.expired_concepts = set(data.get("expired_concepts", []))
        self.max_unsuccessful_uses = data.get("max_unsuccessful_uses", 3)

        if "original_concepts" in data:
            self.original_concepts = list(data["original_concepts"])
        else:
            self.original_concepts = [c for c, usage in self.concept_usage.items() if usage.is_original]

        self.concept_usage = {}
        if "concept_usage" in data:
            for concept, usage_data in data["concept_usage"].items():
                self.concept_usage[concept] = ConceptUsage.from_dict(usage_data)
        else:
            original_concepts = set(self.original_concepts)
            if not original_concepts:
                original_concepts = set()
                for g, action_val, concepts in data["concept_history"]:
                    if g == 0 and action_val in ["add_no_concept", "recombination"]:
                        for c in concepts:
                            original_concepts.add(c)

            for concept in self.all_concepts:
                is_original = concept in original_concepts
                self.concept_usage[concept] = ConceptUsage(is_original=is_original)

        self.concept_history = []
        for g, a_value, c in data["concept_history"]:
            try:
                action = Action(a_value)
                self.concept_history.append((g, action, c))
            except ValueError:
                pass

        self.action_history = []
        for g, a_value in data["action_history"]:
            try:
                action = Action(a_value)
                self.action_history.append((g, action))
            except ValueError:
                pass
