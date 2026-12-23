
import numpy as np
import torch

from src.training.train import train_model


def test_train_returns_model():
    X = np.random.default_rng(42).random(
        (100, 784)
    ).astype(np.float32)

    y = np.random.default_rng(42).integers(
        0, 10, size=100
    )

    model = train_model(
        X,
        y,
        epochs=2,
        batch_size=32,
        seed=42
    )

    assert isinstance(model, torch.nn.Module)


def test_trained_model_output_shape():
    X = np.random.default_rng(42).random(
        (100, 784)
    ).astype(np.float32)

    y = np.random.default_rng(42).integers(
        0, 10, size=100
    )

    model = train_model(
        X,
        y,
        epochs=1,
        batch_size=32,
        seed=42
    )

    model.eval()

    with torch.no_grad():
        output = model(torch.tensor(X[:5]))

    assert output.shape == (5, 10)


def test_training_updates_parameters():
    X = np.random.default_rng(42).random(
        (100, 784)
    ).astype(np.float32)

    y = np.random.default_rng(42).integers(
        0, 10, size=100
    )

    torch.manual_seed(42)

    from src.models.ann import ANN

    initial_model = ANN()

    initial_parameters = [
        p.detach().clone()
        for p in initial_model.parameters()
    ]

    trained_model = train_model(
        X,
        y,
        epochs=2,
        batch_size=32,
        seed=42
    )

    updated_parameters = list(trained_model.parameters())

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            initial_parameters,
            updated_parameters
        )
    )


if __name__ == "__main__":

    tests = [
        test_train_returns_model,
        test_trained_model_output_shape,
        test_training_updates_parameters,
    ]

    passed = 0

    for test in tests:
        try:
            test()
            print(f"PASS: {test.__name__}")
            passed += 1

        except Exception as error:
            print(f"FAIL: {test.__name__}")
            print(f"Reason: {error}")
            raise

    print(f"\nResults: {passed}/{len(tests)} tests passed")
