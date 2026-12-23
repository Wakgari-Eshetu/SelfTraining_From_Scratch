
import numpy as np

from src.data.preprocess import preprocess_images, preprocess_labels


def test_preprocess_images_shape():
    images = np.zeros((100, 28, 28), dtype=np.uint8)

    result = preprocess_images(images)

    assert result.shape == (100, 784)


def test_preprocess_images_dtype():
    images = np.zeros((10, 28, 28), dtype=np.uint8)

    result = preprocess_images(images)

    assert result.dtype == np.float32


def test_preprocess_images_normalization():
    images = np.array(
        [[[0, 128], [255, 64]]],
        dtype=np.uint8
    )

    result = preprocess_images(images)

    assert np.isclose(result.min(), 0.0)
    assert np.isclose(result.max(), 1.0)
    assert np.isclose(result[0, 1], 128 / 255.0)


def test_preprocess_images_preserves_values():
    images = np.arange(784, dtype=np.uint16)
    images = (images % 256).astype(np.uint8)
    images = images.reshape(1, 28, 28)

    result = preprocess_images(images)

    expected = images.reshape(1, 784).astype(np.float32) / 255.0

    np.testing.assert_allclose(result, expected)


def test_preprocess_labels_dtype():
    labels = np.array([1, 2, 3], dtype=np.int32)

    result = preprocess_labels(labels)

    assert result.dtype == np.int64


def test_preprocess_labels_preserves_values():
    labels = np.array([0, 3, 5, 9], dtype=np.int32)

    result = preprocess_labels(labels)

    np.testing.assert_array_equal(result, labels)


if __name__ == "__main__":

    tests = [
        test_preprocess_images_shape,
        test_preprocess_images_dtype,
        test_preprocess_images_normalization,
        test_preprocess_images_preserves_values,
        test_preprocess_labels_dtype,
        test_preprocess_labels_preserves_values,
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

    print(f"\nResults: {passed}/{len(tests)} tests passed")

    assert passed == len(tests), "Some preprocessing tests failed!"
