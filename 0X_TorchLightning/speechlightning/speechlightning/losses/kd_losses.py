import torch.nn
from torch import nn

from speechlightning.utils import GraphModule


class Adjusted_CosineSimilarity(torch.nn.CosineSimilarity):
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        cos_sim = super().forward(x1.abs(), x2.abs())
        return 1 - cos_sim


class FreqAdapKDLoss(GraphModule):
    """
    This module implements the frequency-adaptive loss for knowledge distillation as described by Yuan at el in

    X. Yuan et al. “Dynamic Frequency-Adaptive Knowledge Distillation for
    Speech Enhancement”. In: Proc. of ICASSP. Hyderabad, India, April 2025, pp. 1-5.
    """

    def __init__(self,
                 loss_function: torch.nn.Module = Adjusted_CosineSimilarity(dim=0),
                 hf_loss=torch.nn.MSELoss(reduce=False),
                 stud_loss=torch.nn.MSELoss(reduce=False), #BraunLoss(), #
                 alpha=0.25, beta=0.25, eps=1e-8
                 ):
        super().__init__()

        self.loss_function = loss_function
        self.hf_loss = hf_loss
        self.stud_loss = stud_loss
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:

        teacher: torch.tensor       = batch[1]
        student: torch.tensor       = batch[0]
        ground_truth: torch.tensor      = batch[2]

        # student_time: torch.tensor      = batch[2]
        # ground_truth_time: torch.tensor = batch[3]

        self.stud_loss.to(student.device)

        #expected input: Batch_index x Frequency_bin x Frame_index
        B, F, T = teacher.shape

        #maximum of frequency bins up until the respective one in the teacher
        max_teacher = torch.cummax(torch.abs(teacher), dim=1).values

        # first-order derivative of the maximum
        diff_max_teacher = torch.zeros(B, F-2, T, device=teacher.device)
        diff_max_teacher = (max_teacher[:, 101:-101, :] - max_teacher[:, 100:-102, :]) / (max_teacher[:, 100:-102, :] + self.eps)

        #detect threshold
        m = torch.argmax(diff_max_teacher, dim=1) + 100 # add offset of 100 due to slicing above

        # create threshold mask and calculate loss below and above threshold
        threshold_mask = torch.zeros(B, F, T, device=teacher.device)

        for b in range(B):
            for t in range(T):
                threshold_mask[b, m[b, t]:, t] = 1

        # threshold_mask = threshold_mask.type(torch.bool)

        # # calculate loss
        # loss_low = torch.nanmean(self.loss_function(student[~threshold_mask], teacher[~threshold_mask]))
        # hf_loss = torch.nanmean(self.hf_loss(
        #     torch.view_as_real(student[~threshold_mask]),
        #     torch.view_as_real(teacher[~threshold_mask])))
        # loss_high = self.beta * torch.nanmean(self.loss_function(
        #     student[threshold_mask],
        #     teacher[threshold_mask]
        #     )) + (1 - self.beta) * hf_loss
        loss_low = torch.nanmean(self.loss_function(student * (1 - threshold_mask), teacher * (1 - threshold_mask)))
        hf_loss = torch.nanmean(self.hf_loss(torch.view_as_real(student * (1 - threshold_mask)), torch.view_as_real(teacher * (1 - threshold_mask))))
        loss_high = self.beta * torch.nanmean(self.loss_function(student * threshold_mask, teacher * threshold_mask)) + (1 - self.beta) * hf_loss

        total_KD_loss = loss_low + loss_high # + self.eps)

        stud_loss = torch.nanmean(self.stud_loss(torch.view_as_real(student),
                                   torch.view_as_real(ground_truth)
                                   )) #+ self.eps)

        total_loss = self.alpha * total_KD_loss + (1 - self.alpha) * stud_loss

        return total_loss, m.type(torch.float32).mean(), loss_low, loss_high, hf_loss, stud_loss


class PatchKDLoss(GraphModule):
    """
    This module implements the patch-based loss for knowledge distillation as described by Kim et al. in

    D. Kim et al. “DISPATCH: Distilling Selective Patches for Speech Enhancement”, Sep 2025.
    """

    def __init__(self,
                 KD_loss : torch.nn.Module = Adjusted_CosineSimilarity(dim=-2),
                 standard_loss_function: torch.nn.Module = nn.MSELoss(reduce=False),
                 k: float = 0.8,
                 p: int = 20,
                 ):
        super().__init__()

        self.KD_loss = KD_loss
        self.standard_loss_function = standard_loss_function
        self.k = k
        self.p = p

    def forward(self, batch: torch.tensor, meta: torch.tensor) -> torch.tensor:

        teacher_freq: torch.tensor       = batch[1]
        student_freq: torch.tensor       = batch[0]
        ground_truth_freq: torch.tensor = batch[2]

        #expected input for frequency-domain signals: Batch_index x Frequency_bin x Frame_index
        B, F, T = teacher_freq.shape

        # calculate standard loss
        standard_loss_student = self.standard_loss_function(student_freq, ground_truth_freq)
        standard_loss_teacher = self.standard_loss_function(teacher_freq, ground_truth_freq)

        # knowledge gap
        KGS = standard_loss_student - standard_loss_teacher

        # select top-k patches with highest knowledge gap, patches on freq. axis
        KGS_flat = KGS.view(B, F//self.p, self.p, T).mean(dim=2).view(B, -1)
        # KGS_flat = KGS.view(B, -1, self.p).mean(dim=2)
        _, topk_indices = torch.topk(KGS_flat, int(self.k * F * T / self.p), dim=1)
        mask = torch.zeros_like(KGS_flat)
        mask.scatter_(1, topk_indices, 1)
        mask = mask.view(B, F//self.p, T)
        mask = mask.repeat_interleave(self.p, dim=1)

        # calculate KD loss on selected patches
        kd_loss = self.KD_loss(student_freq * mask, teacher_freq * mask).sum() / (self.k * F * T * B)

        # combine losses
        total_loss = kd_loss + (standard_loss_student * (1-mask)).sum() / ((1 - self.k) * F * T * B)

        return total_loss