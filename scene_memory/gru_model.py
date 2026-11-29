'''
The learned change detector. Instead of hand-set thresholds, a gated recurrent unit (GRU) reads each
object's observations x_1, x_2, ... one frame at a time and keeps a hidden state h_t = GRU(x_t, h_{t-1})
that summarizes the history (proposal, General approach). A linear layer then turns h_t into scores for
unchanged / moved / not visible, like the classifier head on top of a CNN in lecture 13.

Why a recurrent network: the rule-based detector only remembers two numbers (how long the object has been
missing, how many frames it has been far away). The GRU can learn other patterns from data, e.g. that a
missing object whose last detections had low confidence was probably occluded, not removed.

The GRU is the one part not covered in lecture; it is described in the report's Methodology section
(Cho et al. 2014). In PyTorch it is used exactly like any other layer.
'''
import numpy as np
import torch
import torch.nn as nn

from scene_memory.features import NUM_FEATURES


class ChangeGRU(nn.Module):

    def __init__(self, input_size=NUM_FEATURES, hidden_size=32, num_states=3):
        super().__init__()
        # one layer and a small hidden size: we only have a few hundred object sequences, and a
        # bigger network would just memorize them (overfitting, lecture 13)
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_states)

    def forward(self, features, hidden=None):
        '''
        Arg(s):
            features : torch.Tensor B x T x NUM_FEATURES
            hidden : torch.Tensor 1 x B x hidden_size or None (starts at zeros)
        Returns:
            torch.Tensor : B x T x num_states logits, one prediction per frame
            torch.Tensor : 1 x B x hidden_size final hidden state
        '''
        outputs, hidden = self.gru(features, hidden)
        return self.classifier(outputs), hidden


def load_checkpoint(path):
    '''
    Arg(s):
        path : str checkpoint written by scripts/train_gru.py
    Returns:
        ChangeGRU : model in eval mode on cpu
    '''
    checkpoint = torch.load(path, map_location='cpu')
    model = ChangeGRU(checkpoint['input_size'], checkpoint['hidden_size'], checkpoint['num_states'])
    model.load_state_dict(checkpoint['model_state'])
    return model.eval()


@torch.no_grad()
def predict_sequence(model, features):
    '''
    Runs the GRU over one whole object sequence

    Arg(s):
        model : ChangeGRU
        features : numpy[float32] T x NUM_FEATURES
    Returns:
        numpy[int64] : T predicted states
    '''
    logits, _ = model(torch.from_numpy(features).unsqueeze(0))
    return logits[0].argmax(dim=1).numpy()


class GRUChangeDetector:
    '''
    Frame-by-frame use of the GRU for the live demo: each object keeps its own hidden state, so feeding
    frames one at a time gives the same answers as running the whole sequence at once.
    '''

    def __init__(self, checkpoint_path):
        self.model = load_checkpoint(checkpoint_path)
        self.hidden = {}

    @torch.no_grad()
    def update(self, object_id, features):
        '''
        Arg(s):
            object_id : int
            features : numpy[float32] NUM_FEATURES
        Returns:
            int : predicted state
        '''
        x = torch.from_numpy(np.asarray(features, dtype=np.float32)).view(1, 1, -1)
        logits, self.hidden[object_id] = self.model(x, self.hidden.get(object_id))
        return int(logits[0, 0].argmax())
