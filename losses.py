import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia
class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""
    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps * self.eps)))
        return loss

class EdgeLoss(nn.Module):
    """Edge Loss using Sobel filters"""
    def __init__(self):
        super(EdgeLoss, self).__init__()

    def forward(self, x, y):
        x_edges = kornia.filters.sobel(x)
        y_edges = kornia.filters.sobel(y)
        loss = F.l1_loss(x_edges, y_edges)
        return loss

class RestorationLoss(nn.Module):
    """Composite Loss: Charbonnier + SSIM + Edge Loss"""
    def __init__(self, w_charb=1.0, w_ssim=0.1, w_edge=0.1):
        super(RestorationLoss, self).__init__()
        self.charbonnier = CharbonnierLoss()
        # SSIM Loss is 1 - SSIM. Window size 11 is standard.
        self.ssim_loss = kornia.losses.SSIMLoss(window_size=11, reduction='mean')
        self.edge_loss = EdgeLoss()
        
        self.w_charb = w_charb
        self.w_ssim = w_ssim
        self.w_edge = w_edge

    def forward(self, pred, target):
        loss_charb = self.charbonnier(pred, target)
        loss_ssim = self.ssim_loss(pred, target)
        loss_edge = self.edge_loss(pred, target)
        
        total_loss = (self.w_charb * loss_charb + 
                      self.w_ssim * loss_ssim + 
                      self.w_edge * loss_edge)
        return total_loss, {'charb': loss_charb.item(), 'ssim': loss_ssim.item(), 'edge': loss_edge.item()}
