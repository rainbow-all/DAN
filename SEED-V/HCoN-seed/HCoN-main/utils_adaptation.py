import numpy as np
import torch
import torch.nn.functional as F
import scipy.sparse as sp
from scipy.sparse import csr_matrix
import os
import traceback
import random
import numpy as np
import torch
import torch.nn.functional as F
import scipy.sparse as sp
from scipy.sparse import csr_matrix


def create_hypergraph_data(num_nodes=62, num_hyperedges=62, density=0.1, seed=None):
    """Create a simple random hypergraph incidence matrix H of shape (num_nodes, num_hyperedges).

    Values are 0/1 indicating node membership in hyperedge. Returned as a scipy csr_matrix.
    """
    if seed is not None:
        np.random.seed(seed)
    H = (np.random.rand(num_nodes, num_hyperedges) < density).astype(np.float32)
    # Ensure no empty hyperedge
    for j in range(num_hyperedges):
        if H[:, j].sum() == 0:
            i = np.random.randint(0, num_nodes)
            H[i, j] = 1.0
    return csr_matrix(H)


def prepare_batch_data(X_batch, H_data, device='cpu'):
    """Prepare tensors expected by the HCoN model.

    Args:
        X_batch: numpy array or torch tensor of shape (batch_size, num_nodes, feat_dim)
        H_data: scipy sparse matrix or array-like hypergraph incidence of shape (num_nodes, num_hyperedges)

    Returns:
        hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y

    The returned tensors are all torch.FloatTensor on the requested device.
    """
    # Convert X_batch to numpy then tensor
    if isinstance(X_batch, torch.Tensor):
        X_np = X_batch.cpu().numpy()
    else:
        X_np = np.array(X_batch)

    # Ensure shape: (batch, num_nodes, feat_dim)
    if X_np.ndim == 2:
        # single sample (num_nodes, feat_dim)
        X_np = X_np[np.newaxis, ...]

    batch_size, num_nodes, feat_dim = X_np.shape

    # Normalize samples per-sample (z-score)
    X_norm = np.zeros_like(X_np, dtype=np.float32)
    for i in range(batch_size):
        s = X_np[i]
        mu = s.mean()
        sd = s.std()
        if sd == 0:
            sd = 1.0
        X_norm[i] = (s - mu) / sd

    X_tensor = torch.from_numpy(X_norm).float().to(device)

    # Prepare hypergraph incidence
    if sp.issparse(H_data):
        H = H_data.tocsr()
    else:
        H = csr_matrix(np.array(H_data))

    # hx1: node x hyperedge incidence (num_nodes x num_hyperedges)
    hx1 = torch.from_numpy(H.toarray()).float().to(device)
    # hx2/hx3: hyperedge x node (transpose)
    hx2 = torch.from_numpy(H.T.toarray()).float().to(device)
    hx3 = hx2.clone()

    # For edge-based conv (Y), we reuse the same matrices
    hy1 = hx1.clone()
    hy2 = hx2.clone()
    hy3 = hx3.clone()

    # Edge features Y: create node x hyperedge features for GraphConvolutionX
    # Y should have shape (num_nodes, num_hyperedges) to match in_features_y
    Y = hx1.clone()  # (num_nodes, num_hyperedges)

    return hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y


def create_synthetic_batch_data(num_samples=32, num_nodes=62, feat_dim=310, num_classes=5):
    """Create synthetic batch data and a random hypergraph H."""
    X = np.random.randn(num_samples, num_nodes, feat_dim).astype(np.float32)
    y = np.random.randint(0, num_classes, size=(num_samples,))
    H = create_hypergraph_data(num_nodes=num_nodes, num_hyperedges=num_nodes)
    return X, y, H


def calculate_domain_weights(source_losses, temperature=1.0):
    losses_tensor = torch.tensor(source_losses)
    weights = torch.softmax(-losses_tensor / temperature, dim=0)
    return weights


class EarlyStopping:
    """Simple early stopping utility that saves best model state_dict."""

    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_loss, model, path='checkpoint.pt'):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path)
        self.val_loss_min = val_loss


def load_seed_data(subject_id=1, real_base=r"E:\eeg_dataset\SEED-V\EEG_DE_features"):
    """Load SEED-V .npz file for a subject if present; otherwise return synthetic data.

    Returns:
        X: numpy array (num_trials, time_points, feat_dim)
        y: numpy array (num_trials, time_points) or (num_trials,) when appropriate
        H: scipy csr_matrix incidence (num_nodes, num_hyperedges)
    """
    candidate = os.path.join(real_base, f"{subject_id}_123.npz")
    if not os.path.exists(candidate):
        candidate = os.path.join(real_base, f"{subject_id}.npz")

    if os.path.exists(candidate):
        try:
            data = np.load(candidate, allow_pickle=True)
            print(f"加载真实数据文件: {candidate}，包含 key: {list(data.files)}")

            # Find feature array
            X = None
            for k in ['X', 'x', 'features', 'data', 'de_features', 'eeg']:
                if k in data:
                    X = data[k]
                    break
            if X is None:
                # fallback: first array
                X = data[data.files[0]]

            # Find labels
            y = None
            for k in ['y', 'labels', 'label', 'Y', 'target']:
                if k in data:
                    y = data[k]
                    break

            X = np.array(X)
            if y is not None:
                y = np.array(y)

            # Normalize shapes: expect (num_trials, time_points, feat_dim)
            if X.ndim == 2:
                X = X.reshape(X.shape[0], 1, X.shape[1])
            elif X.ndim == 1:
                X = X.reshape(-1, 1, 1)

            num_trials, time_points, feat_dim = X.shape

            # handle labels
            if y is None:
                y = -1 * np.ones((num_trials, time_points), dtype=int)
            else:
                if y.ndim == 1 and y.shape[0] == num_trials:
                    y = y.reshape(num_trials, 1)
                    if time_points > 1:
                        y = np.repeat(y, time_points, axis=1)
                elif y.ndim == 2:
                    if y.shape[1] != time_points:
                        if y.shape[1] == 1:
                            y = np.repeat(y, time_points, axis=1)
                        else:
                            min_t = min(y.shape[1], time_points)
                            y_new = np.zeros((num_trials, time_points), dtype=int)
                            y_new[:, :min_t] = y[:, :min_t]
                            if time_points > y.shape[1]:
                                y_new[:, y.shape[1]:] = y[:, -1][:, None]
                            y = y_new
                else:
                    y = np.zeros((num_trials, time_points), dtype=int)

            # Build a simple hypergraph from data (nodes = channels; assume feat_dim divisible by channels)
            # If feat_dim matches 62 * bands (e.g., 310), infer num_nodes
            num_nodes = 62
            try:
                if feat_dim % num_nodes == 0:
                    num_bands = feat_dim // num_nodes
                else:
                    num_bands = 5
            except Exception:
                num_bands = 5

            try:
                from real_hypergraph import create_eeg_hypergraph_from_data
                all_data = X.reshape(-1, feat_dim)
                H = create_eeg_hypergraph_from_data(all_data, num_hyperedges=num_nodes, method='correlation')
                print("使用真实EEG数据构建超图")
            except Exception:
                traceback.print_exc()
                H = create_hypergraph_data(num_nodes=num_nodes, num_hyperedges=num_nodes)

            print(f"被试 {subject_id} - 真实数据已加载: X shape={X.shape}, y shape={y.shape}")
            return X.astype(np.float32), y.astype(int), H

        except Exception as e:
            print(f"加载真实数据失败 ({candidate}): {e}, 将回退到模拟数据。")

    # fallback synthetic
    num_trials = 45
    time_points = 18
    num_channels = 62
    num_bands = 5
    feat_dim = num_channels * num_bands

    np.random.seed(subject_id)
    X = np.random.randn(num_trials, time_points, feat_dim).astype(np.float32)
    subject_offset = np.random.randn(1, 1, feat_dim) * 0.3
    X += subject_offset
    y = np.random.randint(0, 5, size=(num_trials, time_points))

    try:
        from real_hypergraph import create_eeg_hypergraph_from_data
        all_data = X.reshape(-1, feat_dim)
        H = create_eeg_hypergraph_from_data(all_data, num_hyperedges=num_channels, method='correlation')
        print("使用真实EEG数据构建超图")
    except Exception:
        traceback.print_exc()
        H = create_hypergraph_data(num_nodes=num_channels, num_hyperedges=num_channels)

    print(f"被试 {subject_id}: X shape={X.shape}, y shape={y.shape}")
    return X, y, H


def create_domain_splits(subjects_list=None, target_subject=16):
    if subjects_list is None:
        subjects_list = list(range(1, 16))
    source_domains = subjects_list
    target_domain = [target_subject]
    return source_domains, target_domain


def evaluate_model(model, test_loader, device='cpu'):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (X_batch, y_batch, H_data) in enumerate(test_loader):
            hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y = prepare_batch_data(X_batch, H_data, device)

            outputs = None
            # model may return different signatures
            try:
                out = model(hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y)
                if isinstance(out, tuple):
                    outputs = out[0]
                else:
                    outputs = out
            except Exception:
                # last resort: try without hx tensors
                outputs = model(X_tensor)

            # Use last time point labels if provided per-timepoint
            if isinstance(y_batch, torch.Tensor):
                y_np = y_batch.cpu().numpy()
            else:
                y_np = np.array(y_batch)

            if y_np.ndim == 2:
                y_true = torch.from_numpy(y_np[:, -1]).long().to(device)
            else:
                y_true = torch.from_numpy(y_np).long().to(device)

            if outputs is None:
                continue

            if outputs.dim() == 2 and outputs.size(0) == 1:
                outputs = outputs.squeeze(0)

            loss = F.cross_entropy(outputs, y_true)
            total_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += y_true.size(0)
            correct += (predicted == y_true).sum().item()

    if total == 0:
        return float('nan'), 0.0
    avg_loss = total_loss / (batch_idx + 1)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_idx, (X_batch, y_batch, H_data) in enumerate(test_loader):
            # 准备数据
            hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y = prepare_batch_data(
                X_batch, H_data, device
            )
            
            # 前向传播
            outputs, domain_loss, _ = model(
                hx1, hx2, hx3, X_tensor, hy1, hy2, hy3, Y
            )
            
            # 计算损失
            y_true = y_batch[:, -1]  # 使用最后一个时间步的标签
            loss = F.cross_entropy(outputs, y_true)
            total_loss += loss.item()
            
            # 计算准确率
            _, predicted = torch.max(outputs.data, 1)
            total += y_true.size(0)
            correct += (predicted == y_true).sum().item()
    
    avg_loss = total_loss / len(test_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy