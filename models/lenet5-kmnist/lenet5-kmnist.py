import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
#os.environ['CUDA_VISIBLE_DEVICES'] = '1'

from keras import Sequential, Input  # noqa
from keras.layers import Dense, Flatten, Conv2D, MaxPooling2D  # noqa
from keras.utils import to_categorical  # noqa
import numpy as np  # noqa


if __name__ == '__main__':
    num_classes = 10

    x_train = np.load('../datasets/kmnist-train-imgs.npz')['arr_0']
    y_train = np.load('../datasets/kmnist-train-labels.npz')['arr_0']
    x_test = np.load('../datasets/kmnist-test-imgs.npz')['arr_0']
    y_test = np.load('../datasets/kmnist-test-labels.npz')['arr_0']
    x_train, x_test = np.expand_dims(x_train, axis=-1), np.expand_dims(x_test, axis=-1)
    x_train, x_test = x_train / 255., x_test / 255.
    y_train, y_test = to_categorical(y_train, num_classes), to_categorical(y_test, num_classes)

    model = Sequential()

    model.add(Input(shape=(28, 28, 1)))
    model.add(Conv2D(6, kernel_size=(5, 5), strides=(1, 1), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Conv2D(16, kernel_size=(5, 5), strides=(1, 1), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Flatten())
    model.add(Dense(120, activation='relu'))
    model.add(Dense(84, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    model.fit(x_train, y_train, epochs=100, validation_data=(x_test, y_test))

    with open('model-info.csv', 'w') as param_file:
        param_file.write('#Parameters,#Train,#Test,#Classes,Test Accuracy\n')
        param_file.write('%d,%d,%d,%d,%f\n' % (model.count_params(),
                                               len(x_train),
                                               len(x_test),
                                               num_classes,
                                               model.evaluate(x_test, y_test, verbose=0)[1]))
    model.save('lenet5-kmnist.keras')
    np.save('test_inputs.npy', x_test)
    np.save('test_outputs.npy', np.argmax(y_test, axis=1))
