import tensorflow as tf

from tensorflow.keras.layers import Layer

class AddMSKToken(Layer):
    """ Create MSK token """
    def __init__(self, 
                 trainable=True,
                 on=['input'],
                 **kwargs):

        super().__init__(**kwargs)

        self.trainable = trainable
        self.on = on

    def build(self, input_shape):
        self.msk_token_variable = tf.Variable(
                        initial_value=tf.constant([[0.0]]),
                        dtype=tf.float32,
                        trainable=self.trainable,)

        self.msk_token = tf.tile(self.msk_token_variable, [input_shape['input'][1],1])
        tf.print(self.msk_token)

    def call(self, inputs, training):
        for key in self.on:
            partial = tf.multiply(inputs[key], 1.-inputs['mask_in'])
            partial_mask = tf.multiply(inputs['mask_in'], self.msk_token)
            partial = tf.add(partial, partial_mask)
            tf.print('partial_partial', partial )
            inputs[key] = partial 
        return inputs

class AddMSKToken3(Layer):
    """ Create MSK token """
    def __init__(self, 
                 trainable=True,
                 on=['input'],
                 **kwargs):

        super().__init__(**kwargs)

        self.trainable = trainable
        self.on = on

    def build(self, input_shape):
        self.msk_token_variable = tf.Variable(
                        initial_value=tf.constant([[0.0]]),
                        dtype=tf.float32,
                        trainable=self.trainable,)
        self.input_shape_variable=input_shape


    def call(self, inputs, training):
        self.msk_token = tf.tile(self.msk_token_variable, [self.input_shape_variable['input'][1],1])
        for key in self.on:
            partial = tf.multiply(inputs[key], 1.-inputs['mask_in'])
            partial_mask = tf.multiply(inputs['mask_in'], self.msk_token)
            partial = tf.add(partial, partial_mask)
            inputs[key] = partial 
        return inputs

#
#class AddMSKToken2(Layer):
#    """Add a mask token to the specified inputs based on a mask.
#
#    Attributes:
#        trainable: A boolean indicating if the mask token is trainable.
#        on: A list of keys indicating which inputs to apply the mask token to.
#    """
#    def __init__(self, trainable=True, on=['input'], **kwargs):
#        super(AddMSKToken2, self).__init__(**kwargs)
#        self.trainable = trainable
#        self.on = on
#
#    def build(self, input_shape):
#        # Since the mask token value might be shared across multiple instances, 
#        # we define it as a weight of the layer.
#        self.msk_token = self.add_weight(
#            shape=(1, 1),
#            initializer=tf.constant_initializer(-1.0e-9),
#            trainable=self.trainable,
#            name="msk_token"
#        )
#        
#        super(AddMSKToken2, self).build(input_shape)
#
#    def call(self, inputs, training=None):
#        if not all(key in inputs for key in self.on + ['mask_in']):
#            raise ValueError("Inputs must contain the specified keys in 'on' and 'mask_in'.")
#
#        # The corrected code processes inputs according to the mask and replaces values accordingly.
#        outputs = {}
#        for key in self.on:
#            input_tensor = inputs[key]
#            mask_tensor = inputs['mask_in']
#            # Broadcasting the mask token to match the input shape
#            msk_token_broadcast = tf.broadcast_to(self.msk_token, tf.shape(input_tensor))
#            # Applying the mask: where mask_tensor is 1, replace input_tensor with msk_token_broadcast
#            outputs[key] = tf.where(tf.cast(mask_tensor, tf.bool), msk_token_broadcast, input_tensor)
#        
#        # Maintaining other keys in inputs unchanged
#        for key in inputs:
#            if key not in outputs:
#                outputs[key] = inputs[key]
#
#        return outputs
    


class AddMSKToken2(Layer):
    """ Create MSK token """
    def __init__(self, 
                 trainable=True,
                 on=['input'],
                 **kwargs):

        super().__init__(**kwargs)

        self.trainable = trainable
        self.on = on

    def build(self, input_shape):
        self.msk_token_variable = tf.Variable(
                        initial_value=tf.constant([[-1.0e-9]]),
                        dtype=tf.float32,
                        trainable=self.trainable,)
        self.input_shape_variable=input_shape


    def call(self, inputs, training):
        self.msk_token = tf.tile(self.msk_token_variable, [self.input_shape_variable['input'][1],1])
        for key in self.on:
            partial = tf.multiply(inputs[key], 1.-inputs['mask_in'])
            partial_mask = tf.multiply(inputs['mask_in'], self.msk_token)
            partial = tf.add(partial, partial_mask)
            tf.print('cris3' )
            inputs[key] = partial 
        return inputs
