import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


class DDPM(nn.Module):

    def __init__(
        self,
        model,
        timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        num_labels=10,
        label_dropout_prob=0.2,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    ):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.device = device
        self.num_labels = num_labels
        self.none_label = num_labels
        self.label_dropout_prob = label_dropout_prob
        
        self.betas = torch.linspace(beta_start, beta_end, timesteps).to(device)
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)
    
    def apply_label_dropout(self, labels):

        batch_size = labels.shape[0]
        mask = torch.rand(batch_size, device=labels.device) < self.label_dropout_prob
        labels = labels.clone()
        labels[mask] = self.none_label
        return labels
    
    def q_sample(self, x_0, t, noise=None):

        if noise is None:
            noise = torch.randn_like(x_0)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
    
    def predict_noise(self, x_t, t, labels=None):

        if labels is not None:
            return self.model(x_t, t, labels)
        return self.model(x_t, t)
    
    def p_mean_variance(self, x_t, t, labels=None):

        pred_noise = self.predict_noise(x_t, t, labels)
        
        sqrt_recip_alphas_t = self.sqrt_recip_alphas[t][:, None, None, None]
        sqrt_recipm1_alphas_cumprod_t = self.sqrt_recipm1_alphas_cumprod[t][:, None, None, None]
        
        mean = sqrt_recip_alphas_t * (
            x_t - self.betas[t][:, None, None, None] * pred_noise / self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        )
        
        variance = self.posterior_variance[t][:, None, None, None]
        log_variance = torch.log(torch.clamp(variance, min=1e-20))
        
        return mean, variance, log_variance
    
    @torch.no_grad()
    def p_sample(self, x_t, t, labels=None):

        mean, variance, _ = self.p_mean_variance(x_t, t, labels)
        
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float()[:, None, None, None]
        
        return mean + nonzero_mask * torch.sqrt(variance) * noise
    
    @torch.no_grad()
    def sample(self, batch_size, channels=3, image_size=32, labels=None):

        x = torch.randn(batch_size, channels, image_size, image_size).to(self.device)
        
        for t in tqdm(reversed(range(self.timesteps)), desc='Sampling', total=self.timesteps):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            x = self.p_sample(x, t_batch, labels)
        
        return x
    
    def training_loss(self, x_0, labels=None, return_x0_pred=False):
        batch_size = x_0.shape[0]
        
        # Apply label dropout for classifier-free guidance
        if labels is not None:
            labels = self.apply_label_dropout(labels)
        
        # Sample random timesteps
        t = torch.randint(0, self.timesteps, (batch_size,), device=self.device).long()
        
        # Sample noise
        noise = torch.randn_like(x_0)
        
        # Get noisy images
        x_t = self.q_sample(x_0, t, noise)
        
        # Predict noise
        pred_noise = self.predict_noise(x_t, t, labels)
        
        # Compute loss (simple MSE)
        loss = F.mse_loss(pred_noise, noise)
        
        if return_x0_pred:
            sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t][:, None, None, None]
            sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
            
            x_0_pred = (x_t - sqrt_one_minus_alphas_cumprod_t * pred_noise) / sqrt_alphas_cumprod_t
        
            return loss, x_0, x_t, x_0_pred
        return loss
    
    @torch.no_grad()
    def ddim_sample(self, batch_size, channels=3, image_size=32, eta=0.0, steps=50, labels=None):
        # Subset of timesteps
        skip = self.timesteps // steps
        timesteps = list(range(0, self.timesteps, skip))
        timesteps.reverse()
        
        # Start from pure noise
        x = torch.randn(batch_size, channels, image_size, image_size).to(self.device)
        
        for i, t in enumerate(tqdm(timesteps, desc='DDIM Sampling')):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            
            # Predict noise
            pred_noise = self.predict_noise(x, t_batch, labels)
            
            # Get alpha values
            alpha_t = self.alphas_cumprod[t]
            alpha_t_prev = self.alphas_cumprod[timesteps[i + 1]] if i < len(timesteps) - 1 else torch.tensor(1.0)
            
            # Predict x_0
            pred_x0 = (x - torch.sqrt(1 - alpha_t) * pred_noise) / torch.sqrt(alpha_t)
            
            # Clip predicted x_0
            pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)
            
            # Direction pointing to x_t
            dir_xt = torch.sqrt(1 - alpha_t_prev - eta**2 * (1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev)) * pred_noise
            
            # Random noise
            noise = torch.randn_like(x) if i < len(timesteps) - 1 else torch.zeros_like(x)
            
            # Compute x_{t-1}
            x = torch.sqrt(alpha_t_prev) * pred_x0 + dir_xt + eta * torch.sqrt((1 - alpha_t_prev) / (1 - alpha_t)) * torch.sqrt(1 - alpha_t / alpha_t_prev) * noise
        
        return x