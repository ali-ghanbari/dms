import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
#os.environ['CUDA_VISIBLE_DEVICES'] = '1'

from keras.layers import Conv2D, BatchNormalization, ReLU, Dense, Input, GlobalAveragePooling2D # noqa
from keras.models import Model # noqa
from keras.utils import to_categorical # noqa
from keras.preprocessing import image_dataset_from_directory # noqa
import numpy as np # noqa


def depthwise_separable_conv(y, filters, kernel_size=3, stride=1):
    y = Conv2D(filters, kernel_size=1, padding='same', strides=stride)(y)
    y = BatchNormalization()(y)
    y = ReLU()(y)
    y = Conv2D(filters, kernel_size=kernel_size, padding='same', strides=stride, groups=filters)(y)
    y = BatchNormalization()(y)
    y = ReLU()(y)
    return y


def dataset_to_numpy(dataset):
    images = []
    labels = []
    for image_batch, label_batch in dataset:
        images.append(image_batch.numpy())
        labels.append(label_batch.numpy())
    return np.concatenate(images), np.concatenate(labels)


if __name__ == '__main__':
    batch_size = 32
    img_size = (224, 224)
    data_dir = '../datasets/caltech-101/101_ObjectCategories'
    train_ds = image_dataset_from_directory(data_dir,
                                            validation_split=0.2,
                                            subset="training",
                                            seed=42,
                                            image_size=img_size,
                                            batch_size=batch_size)
    val_ds = image_dataset_from_directory(data_dir,
                                          validation_split=0.2,
                                          subset="validation",
                                          seed=42,
                                          image_size=img_size,
                                          batch_size=batch_size)
    num_classes = len(train_ds.class_names)
    x_train, y_train = dataset_to_numpy(train_ds)
    x_test, y_test = dataset_to_numpy(val_ds)
    y_train, y_test = to_categorical(y_train, num_classes), to_categorical(y_test, num_classes)

    inputs = Input(shape=(224, 224, 3))
    x = Conv2D(32, kernel_size=3, strides=2, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = depthwise_separable_conv(x, 64, kernel_size=3)
    for f, s in [(128, 2), (128, 1), (256, 2), (256, 1), (512, 2)]:
        x = depthwise_separable_conv(x, f, stride=s)
    x = GlobalAveragePooling2D()(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs, outputs)

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=100)

    with open('model-info.csv', 'w') as param_file:
        param_file.write('#Parameters,#Train,#Test,#Classes,Test Accuracy\n')
        param_file.write('%d,%d,%d,%d,%f\n' % (model.count_params(),
                                               len(x_train),
                                               len(x_test),
                                               num_classes,
                                               model.evaluate(x_test, y_test, verbose=0)[1]))
    model.save('mobilenetv2-caltech101.keras')
    np.save('test_inputs.npy', x_test)
    np.save('test_outputs.npy', np.argmax(y_test, axis=1))
