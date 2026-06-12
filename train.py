import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
import os
from pathlib import Path

from config import *
from model import SpeechCRNN
from data import get_sanity_check_loader, get_librispeech_loaders
from decode import greedy_decode, compute_wer
from vocab import decode


def train_epoch(model, loader, criterion, optimizer, scaler, device, log_every=10):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0

    for batch_idx, (specs, targets, in_lens, tgt_lens) in enumerate(loader):
        specs = specs.to(device)
        targets = targets.to(device)
        in_lens = in_lens.to(device)
        tgt_lens = tgt_lens.to(device)

        # Compute post-CNN lengths
        out_lens = model.out_len(in_lens)

        optimizer.zero_grad()
        with autocast(device.type):
            log_probs = model(specs)  # [B, T', C]
            # CTC expects [T, B, C]
            loss = criterion(
                log_probs.transpose(0, 1),
                targets,
                out_lens,
                tgt_lens
            )

        scaler.scale(loss).backward()
        # Gradients are scaled by AMP; unscale before clipping by norm
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        num_batches += 1

        if log_every and (batch_idx + 1) % log_every == 0:
            avg_loss = total_loss / num_batches
            print(f"  Batch {batch_idx+1}: loss={avg_loss:.4f}")

    return total_loss / max(num_batches, 1)


def evaluate(model, loader, device, split="dev"):
    """Evaluate on validation/test set."""
    model.eval()
    total_loss = 0
    all_refs = []
    all_hyps = []

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    with torch.no_grad():
        for specs, targets, in_lens, tgt_lens in loader:
            specs = specs.to(device)
            targets = targets.to(device)
            in_lens = in_lens.to(device)
            tgt_lens = tgt_lens.to(device)

            out_lens = model.out_len(in_lens)

            with autocast(device.type):
                log_probs = model(specs)
                loss = criterion(log_probs.transpose(0, 1), targets, out_lens, tgt_lens)

            total_loss += loss.item()

            # Decode
            preds = greedy_decode(log_probs, out_lens)
            all_hyps.extend(preds)

            # Ground truth (decode target indices)
            for tgt, tgt_len in zip(targets, tgt_lens):
                ref = decode(tgt[:tgt_len].cpu().tolist())
                all_refs.append(ref)

    avg_loss = total_loss / max(len(loader), 1)
    wer_score = compute_wer(all_refs, all_hyps)

    print(f"\n{split.upper()} Results:")
    print(f"  Loss: {avg_loss:.4f}")
    print(f"  WER: {wer_score:.2%}")
    print(f"  Sample predictions:")
    for i in range(min(3, len(all_refs))):
        print(f"    Ref: {all_refs[i]}")
        print(f"    Hyp: {all_hyps[i]}")

    return avg_loss, wer_score


def train_sanity_check():
    """Train on tiny fixed subset until it overfits (loss near 0)."""
    print("\n" + "="*60)
    print("SANITY CHECK: Overfit on tiny subset")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = SpeechCRNN(N_MELS, N_CLASSES, RNN_HIDDEN, RNN_LAYERS).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = GradScaler(device.type)

    loader = get_sanity_check_loader(batch_size=BATCH_SIZE)

    # The tiny subset is only a few batches per epoch; overfitting needs
    # hundreds of optimizer steps, so loop epochs until the step budget is hit.
    steps_per_epoch = len(loader)
    max_epochs = max(1, -(-SANITY_CHECK_STEPS // steps_per_epoch))  # ceil div

    for epoch in range(max_epochs):
        loss = train_epoch(model, loader, criterion, optimizer, scaler, device,
                           log_every=0)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            steps_done = (epoch + 1) * steps_per_epoch
            print(f"Epoch {epoch+1}/{max_epochs} ({steps_done} steps): avg_loss={loss:.4f}")
        if loss < 0.1:
            print(f"[PASS] Sanity check PASSED at epoch {epoch+1}: model can overfit tiny subset")
            return True

    print(f"[FAIL] Sanity check FAILED: loss={loss:.4f} after {max_epochs * steps_per_epoch} steps")
    print("  -> Check bridge reshape, vocab encoding, or blank index mismatch")
    return False


def train_full():
    """Train on full train-clean-100."""
    print("\n" + "="*60)
    print("FULL TRAINING: train-clean-100")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = SpeechCRNN(N_MELS, N_CLASSES, RNN_HIDDEN, RNN_LAYERS).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = GradScaler(device.type)
    # Halve LR when dev WER stops improving — squeezes out the plateau
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)

    train_loader, dev_loader, test_loader = get_librispeech_loaders(BATCH_SIZE)

    # Create checkpoint dir
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)

    # Resume from the latest checkpoint if one exists
    start_epoch = 0
    ckpts = sorted(ckpt_dir.glob("epoch_*.pt"),
                   key=lambda p: int(p.stem.split("_")[1]))
    if ckpts:
        ckpt = torch.load(ckpts[-1], map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        if ckpt.get('scheduler_state'):
            scheduler.load_state_dict(ckpt['scheduler_state'])
        start_epoch = ckpt['epoch']
        print(f"Resuming from {ckpts[-1]} (epoch {start_epoch})")

    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}  (lr={optimizer.param_groups[0]['lr']:.2e})")
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        print(f"Train loss: {train_loss:.4f}")

        # Evaluate, then let the scheduler react to dev WER
        dev_loss, dev_wer = evaluate(model, dev_loader, device, split="dev")
        scheduler.step(dev_wer)

        # Save checkpoint
        ckpt_path = ckpt_dir / f"epoch_{epoch+1}.pt"
        torch.save({
            'epoch': epoch + 1,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'dev_wer': dev_wer,
        }, ckpt_path)
        print(f"Saved: {ckpt_path}")


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'full':
        # Skip the sanity check when resuming — the pipeline is already proven
        if any(Path("checkpoints").glob("epoch_*.pt")) or train_sanity_check():
            train_full()
    else:
        print("Usage: python train.py [full]")
        print("  (no args): run sanity check only")
        print("  full: run sanity check, then full training")
        train_sanity_check()
