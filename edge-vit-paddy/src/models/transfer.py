import torch


def transfer_phase_a_weights(model, checkpoint_path, device="cpu"):
    """
    Transfer Phase A weights into a fresh Phase B model.

    Copies all compatible tensors and transfers the three
    existing class weights into the first three Phase B classes.
    The remaining seven class weights stay freshly initialized.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    expected_classes = ["Leaf Blast", "Brown Spot", "Healthy"]

    if checkpoint.get("class_labels") != expected_classes:
        raise ValueError(
            "Phase A checkpoint classes do not match expected classes."
        )

    if checkpoint.get("num_classes") != 3:
        raise ValueError("Expected a 3-class Phase A checkpoint.")

    old_state = checkpoint["model_state_dict"]
    new_state = model.state_dict()

    classifier_weight = "head.head.3.weight"
    classifier_bias = "head.head.3.bias"

    transferred = []

    for key, old_tensor in old_state.items():

        if key in {classifier_weight, classifier_bias}:
            continue

        if key not in new_state:
            raise ValueError(f"Missing Phase B parameter: {key}")

        if old_tensor.shape != new_state[key].shape:
            raise ValueError(
                f"Shape mismatch for {key}: "
                f"{tuple(old_tensor.shape)} vs "
                f"{tuple(new_state[key].shape)}"
            )

        new_state[key] = old_tensor.clone()
        transferred.append(key)

    # Transfer the three existing class weights and biases.
    phase_b_weight = new_state[classifier_weight].clone()
    phase_b_bias = new_state[classifier_bias].clone()

    phase_a_weight = old_state[classifier_weight]
    phase_a_bias = old_state[classifier_bias]

    if phase_a_weight.shape[1:] != phase_b_weight.shape[1:]:
        raise ValueError("Classifier feature dimensions do not match.")

    if phase_a_weight.shape[0] != 3 or phase_b_weight.shape[0] != 10:
        raise ValueError("Unexpected classifier dimensions.")

    phase_b_weight[:3] = phase_a_weight.clone()
    phase_b_bias[:3] = phase_a_bias.clone()

    new_state[classifier_weight] = phase_b_weight
    new_state[classifier_bias] = phase_b_bias

    model.load_state_dict(new_state, strict=True)

    print(f"Transferred compatible tensors: {len(transferred)}")
    print("Transferred classifier classes: 3")
    print("Newly initialized classifier classes: 7")

    return model
