import torch

if __name__ == "__main__":

    weights_path = (
        "./CT-CLIP_v2.pt"
    )
    weights = torch.load(weights_path, map_location="cpu")


    vision_encoder_weights = {}
    for key, value in weights.items():
        if key.startswith("visual_transformer"):
            new_key = key.replace("visual_transformer.", "", 1)
            vision_encoder_weights[new_key] = value


    torch.save(
        vision_encoder_weights,
        "./clip_visual_encoder.pt",
    )