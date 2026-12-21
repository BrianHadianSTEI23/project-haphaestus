"""Core spiking neuron primitives (B03): LIF and polynomial LNM."""

from .lif import LIFNeuron
from .lnm import LNMNeuron, build_neuron
from .surrogate import ATanSurrogate, spike_fn

__all__ = ["ATanSurrogate", "spike_fn", "LIFNeuron", "LNMNeuron", "build_neuron"]
