import tensorflow as tf

def make_pred(model, img_path):
    """
    Makes a prediction for a given image using a segmentation model.

    Parameters
    ----------
    model : TFSegformerForSemanticSegmentation
        The segmentation model to use for prediction.
    img_path : str
        The path to the image for which to make a prediction.

    Returns
    -------
    pred_output : tensorflow.python.framework.ops.EagerTensor
        The output of the model's prediction method, which is a tensor containing the predicted segmentation mask.
    """
    img_tensor = load_image_as_tensor(img_path, color_mode='rgb')
    img_tensor_normalised = normalize_image(img_tensor)
    input_image = tf.transpose(img_tensor_normalised, (2, 0, 1))
    input_images = tf.expand_dims(input_image, axis=0)
    pred_output = model.predict(input_images)
    return pred_output

def pred_to_softmax(pred_output):
    """
    Converts the output of a segmentation model's prediction method to a softmax probability mask.

    Parameters
    ----------
    pred_output : tensorflow.python.framework.ops.EagerTensor
        The output of the model's prediction method, which is a tensor containing the predicted segmentation mask.

    Returns
    -------
    pred_softmax : tensorflow.python.framework.ops.EagerTensor
        A tensor containing the predicted softmax probability mask.
    """
    pred_logits = pred_output.logits
    pred_softmax = tf.nn.softmax(pred_logits, axis=1)
    pred_softmax = pred_softmax[:, 1, :, :]
    pred_softmax = pred_softmax[0]
    pred_softmax = tf.expand_dims(pred_softmax, -1)
    return pred_softmax

def pred_to_argmax(pred_output):
    pred_logits = pred_output.logits
    pred_argmax = tf.math.argmax(pred_logits, axis=1)[0]
    pred_argmax = tf.expand_dims(pred_argmax, -1)
    return pred_argmax

def load_image_as_tensor(img_path, color_mode='rgb'):
    img_pil = tf.keras.utils.load_img(img_path, color_mode=color_mode)
    img_array = tf.keras.utils.img_to_array(img_pil)
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.uint8)
    return img_tensor

def normalize_image(input_image):
    mean = tf.constant([0.485, 0.456, 0.406])
    std = tf.constant([0.229, 0.224, 0.225])
    input_image = tf.image.convert_image_dtype(input_image, tf.float32)
    input_image = (input_image - mean) / tf.maximum(std, tf.keras.backend.epsilon())
    return input_image
