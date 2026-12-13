"""Self-learning: neural nets (micro + deep), transformer, encoder, Q-learning."""
from .adam import AdamOptimizer
from .byte_tokenizer import ByteLevelTokenizer, ByteMapper, ModelTokenizer
from .deep_net import DeepNet
from .encoder import HashingEncoder
from .hybrid_next_token import fluency, predict_next
from .learner import LearningModule
from .micro_net import MicroNet
from .next_token import NextTokenModel, TokenPrediction
from .qlearn import QLearningAgent
from .transformer import TransformerConfig, TransformerLM, TransformerTrainingReport

__all__ = [
    "AdamOptimizer", "ByteLevelTokenizer", "ByteMapper", "DeepNet",
    "HashingEncoder", "LearningModule", "MicroNet",
    "ModelTokenizer", "NextTokenModel", "QLearningAgent", "TokenPrediction",
    "TransformerConfig", "TransformerLM", "TransformerTrainingReport",
    "fluency", "predict_next",
]
