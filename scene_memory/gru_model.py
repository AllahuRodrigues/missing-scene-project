'''
Learned change detector: a GRU reads each object's features one frame at a time and a linear head
scores unchanged / moved / not visible (proposal, General approach).
The GRU is not from lecture, see the report's Methodology section (Cho et al. 2014).
'''
import numpy as np
import torch
import torch.nn as nn

from scene_memory.features import NUM_FEATURES


class ChangeGRU(nn.Module):

    def __init__(self, input_size=NUM_FEATURES, hidden_size=32, num_states=3):
        super().__init__()
        # small on purpose, a bigger net would just memorize our few hundred sequences (overfitting, lecture 13)
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_states)

    def forward(self, features, hidden=None):
        '''
        Runs the GRU and the classifier over a batch of sequences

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
    Loads a trained ChangeGRU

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
    Frame-by-frame GRU for the live demo, one hidden state per object
    '''

    def __init__(self, checkpoint_path):
        self.model = load_checkpoint(checkpoint_path)
        self.hidden = {}

    @torch.no_grad()
    def update(self, object_id, features):
        '''
        Feeds one frame of one object through the GRU

        Arg(s):
            object_id : int
            features : numpy[float32] NUM_FEATURES
        Returns:
            int : predicted state
        '''
        x = torch.from_numpy(np.asarray(features, dtype=np.float32)).view(1, 1, -1)
        logits, self.hidden[object_id] = self.model(x, self.hidden.get(object_id))
        return int(logits[0, 0].argmax())
