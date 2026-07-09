import torch

def reproducible_error():
    B, L, D = 2, 5, 4
    hidden = torch.randn(B, L, D)
    mask_vals = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]]) # (B, L)
    mask = mask_vals.unsqueeze(-1).float() # (B, L, 1)

    print(f"Hidden shape: {hidden.shape}")
    print(f"Mask shape: {mask.shape}")

    try:
        masked_hidden = hidden.clone()
        # This checks the problematic line from src/pooling.py
        masked_hidden[mask == 0] = -1e9
        print("Direct indexing SUCCEEDED (Unexpected)")
    except IndexError as e:
        print(f"Direct indexing FAILED as expected: {e}")
    except Exception as e:
        print(f"Direct indexing FAILED with other error: {type(e).__name__}: {e}")

    # Check the proposed fix
    try:
        filled = hidden.masked_fill(mask == 0, -1e9)
        print("masked_fill SUCCEEDED")
        print(f"Result shape: {filled.shape}")
    except Exception as e:
        print(f"masked_fill FAILED: {e}")

if __name__ == "__main__":
    reproducible_error()
