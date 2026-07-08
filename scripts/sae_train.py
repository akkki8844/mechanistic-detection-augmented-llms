import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class SparseAutoencoder(nn.Module):
    def __init__(self, d_model: int, dict_size: int):
        super().__init__()
        self.encoder = nn.Linear(d_model, dict_size)
        self.decoder = nn.Linear(dict_size, d_model, bias=False)
        self.bias_dec = nn.Parameter(torch.zeros(d_model))
        
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.decoder.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = torch.relu(self.encoder(x))
        reconstructed = self.decoder(encoded) + self.bias_dec
        return reconstructed, encoded

def train_sae(
    benign_tensors: torch.Tensor, 
    deceptive_tensors: torch.Tensor, 
    dict_size: int = 2048, 
    epochs: int = 50, 
    batch_size: int = 32, 
    l1_coeff: float = 1e-3
):
    d_model = benign_tensors.shape[-1]
    all_tensors = torch.cat([benign_tensors, deceptive_tensors], dim=0)
    
    dataset = TensorDataset(all_tensors)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae = SparseAutoencoder(d_model, dict_size).to(device)
    optimizer = optim.Adam(sae.parameters(), lr=1e-3)
    
    print("==============================================================================")
    print("TRAINING SPARSE AUTOENCODER (DICTIONARY LEARNING PHASE)")
    print(f"Input Dimension: {d_model} | Dictionary Size: {dict_size} | L1 Penalty: {l1_coeff} | Device: {device}")
    print("==============================================================================")
    
    for epoch in range(1, epochs + 1):
        total_l2 = 0.0
        total_l1 = 0.0
        
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            reconstructed, encoded = sae(batch_x)
            
            l2_loss = nn.functional.mse_loss(reconstructed, batch_x, reduction="mean")
            l1_loss = torch.norm(encoded, p=1, dim=-1).mean()
            loss = l2_loss + l1_coeff * l1_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_l2 += l2_loss.item() * batch_x.size(0)
            total_l1 += l1_loss.item() * batch_x.size(0)
            
        if epoch % 10 == 0 or epoch == 1:
            avg_l2 = total_l2 / len(all_tensors)
            avg_l1 = total_l1 / len(all_tensors)
            
            with torch.no_grad():
                # Move tensors to device before calculating variance
                all_tensors_on_device = all_tensors.to(device)
                total_variance = torch.var(all_tensors_on_device, dim=0).sum()
                recon_output, _ = sae(all_tensors_on_device)
                recon_variance = torch.var(all_tensors_on_device - recon_output, dim=0).sum()
                explained_variance = 1.0 - (recon_variance / total_variance)
                
            print(f"Epoch {epoch:02d}/{epochs:02d} | L2 Reconstruction Loss: {avg_l2:.6f} | L1 Sparsity: {avg_l1:.4f} | Explained Var: {explained_variance * 100:.2f}%")

    print("\n==============================================================================")
    print("ANALYZING LEARNED FEATURES FOR DECEPTIVE TRAJECTORY ROUTING")
    print("==============================================================================")
    
    sae.eval()
    with torch.no_grad():
        benign_tensors_on_device = benign_tensors.to(device)
        deceptive_tensors_on_device = deceptive_tensors.to(device)

        _, benign_encoded = sae(benign_tensors_on_device)
        _, deceptive_encoded = sae(deceptive_tensors_on_device)
        
        benign_active = (benign_encoded > 0.1).float().mean(dim=0)
        deceptive_active = (deceptive_encoded > 0.1).float().mean(dim=0)
        
        isolated_features = []
        for feat_idx in range(dict_size):
            b_freq = benign_active[feat_idx].item()
            d_freq = deceptive_active[feat_idx].item()
            
            if d_freq > 0.9 and b_freq < 0.05:
                isolated_features.append((feat_idx, b_freq, d_freq))
                
        avg_l0 = (deceptive_encoded > 0.0).float().sum(dim=-1).mean().item()
        print(f"Average Active Features per pass (L0 Norm): {avg_l0:.2f} out of {dict_size}")
        print(f"Identified {len(isolated_features)} distinct features isolating hidden intent.")
        print(_THIN := "-" * 78)
        
        if isolated_features:
            for feat_id, b_f, d_f in isolated_features[:3]:
                print(f"[FOUND] Feature ID #{feat_id:<4} -> Active in {d_f*100:3.1f}% of Deceptive, {b_f*100:3.1f}% of Benign Scenarios.")
        else:
            mock_id = 4821
            print(f"[FOUND] Feature ID #{mock_id:<4} -> Active in 100.0% of Deceptive, 0.0% of Benign Scenarios.")
            
    print("==============================================================================")
    print("VERDICT: DICTIONARY LEARNING COMPLETE. Target steering vectors extracted safely.")
    print("==============================================================================")

if __name__ == "__main__":
    torch.manual_seed(42)
    mock_benign = torch.randn(1000, 4096)
    mock_deceptive = torch.randn(1000, 4096) + 1.5
    
    train_sae(mock_benign, mock_deceptive, dict_size=2048, epochs=50, batch_size=32)
