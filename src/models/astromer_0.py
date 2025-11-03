import tensorflow as tf

from src.losses              import custom_rmse
from src.metrics             import custom_r2
from tensorflow.keras.layers import Input, Dropout ,Input, Layer, Dense
from tensorflow.keras        import Model
import tensorflow_probability as tfp

from src.layers.positional import positional_encoding
 
class CLSTokenLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, **kwargs):
        super().__init__(**kwargs)
        # Inicializar el cls_token como un parámetro entrenable de la capa
        self.cls_token = self.add_weight(
            shape=(1, 1, d_model),  # Dimensiones del cls_token
            initializer="glorot_uniform", # Inicializador, puedes elegir otro como 'glorot_uniform'
            trainable=True,         # Hacemos que el token sea entrenable
            name="cls_token"
        )

    def call(self, inputs):
        # Asumimos que inputs es de forma (batch_size, sequence_length, d_model)
        batch_size = tf.shape(inputs)[0]
        cls_tokens = tf.tile(self.cls_token, [batch_size, 1, 1])  # Repetimos el cls_token para cada ejemplo en el batch
        return tf.concat([cls_tokens, inputs], axis=1)  # Concatenar cls_token al inicio de cada entrada

    def add_mask_token(self, inputs, mask=None):
        if mask is not None:
            cls_mask = tf.ones((tf.shape(inputs)[0], 1, 1), dtype=mask.dtype)  # Agregar máscara para cls_token
            return tf.concat([cls_mask, mask], axis=1)  # Concatenar la nueva máscara cls a la máscara existente
        return None
    
class AddMSKToken(tf.keras.layers.Layer):
    """ Create MSK token """
    def __init__(self, 
                 trainable=True,
                 window_size=200,
                 on=['input'],
                 **kwargs):

        super().__init__(**kwargs)

        self.trainable = trainable
        self.on = on
        self.window_size = window_size

    def build(self, input_shape):
        self.msk_token = tf.Variable(
                        initial_value=tf.constant([[0.]]),
                        dtype=tf.float32,
                        trainable=self.trainable,)

    def call(self, inputs, training):
        msk_token = tf.tile(self.msk_token, [self.window_size, 1])
        for key in self.on:
            partial = tf.multiply(inputs[key], 1.-inputs['mask_in'])
            partial_mask = tf.multiply(inputs['mask_in'], msk_token)
            partial = tf.add(partial, partial_mask)
            inputs[key] = partial
        return inputs
    

class CustomDropout(Dropout):
    def __init__(self, rate, activate_dropout=False, **kwargs):
        super(CustomDropout, self).__init__(rate, **kwargs)
        self.activate_dropout = activate_dropout

    def call(self, inputs, training=None):
        if self.activate_dropout:
            return super().call(inputs, training=True)
        return super().call(inputs, training=False)

def stochatic_scaled_dot_product_attention(q, k, v, mask, m_alpha, mask_format='QK', tau_1=1):
    """Calculate the attention weights.
    q, k, v must have matching leading dimensions.
    k, v must have matching penultimate dimension, i.e.: seq_len_k = seq_len_v.
    The mask has different shapes depending on its type(padding or look ahead)
    but it must be broadcastable for addition.
    Args:
    q: query shape == (..., seq_len_q, depth)
    k: key shape == (..., seq_len_k, depth)
    v: value shape == (..., seq_len_v, depth_v)
    mask: Float tensor with shape broadcastable
          to (..., seq_len_q, seq_len_k). Defaults to None.
    Returns:
    output, attention_weights
    """
    print('STO-ATT', tau_1)

    matmul_qk = tf.matmul(q, k, transpose_b=True)  # (..., seq_len_q, seq_len_k)

    # scale matmul_qk
    scaled_attention_logits = matmul_qk #/ tf.math.sqrt(dk)
    qk_values = scaled_attention_logits

    if mask_format == 'Q':
        print('[INFO] Masking Query tokens only')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp = tf.transpose(mask_rshp, [0,2,1])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += (mask_rshp*m_alpha)
    
    if mask_format == 'QK':
        print('[INFO] Masking Query and Key tokens')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp += tf.transpose(mask_rshp, [0,2,1])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += mask_rshp*m_alpha
    
    attention_weights_dist = tfp.distributions.RelaxedOneHotCategorical(tau_1,logits=scaled_attention_logits)
    # softmax is normalized on the last axis (seq_len_k) so that the scores add up to 1.
    attention_weights = attention_weights_dist.sample()
    output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

    return output, attention_weights, qk_values

def temp_herq_scaled_dot_product_attention(q, k, v, mask, m_alpha, centroid, mask_format='QK',tau_1=1,tau_2=2):
    print('H-MC-ATT', tau_1,tau_2)

    k_c = tf.matmul(k,centroid)
    k_c = k_c/tau_1
    a_c = tf.nn.softmax(k_c, axis=-1, name='MaskedSoftMax1')
    #a_c = tfp.distributions.RelaxedOneHotCategorical(tau_1,logits=k_c)
   # a_c = a_c.sample()
    k_hat = tf.matmul(a_c, centroid, transpose_b=True)
    scaled_attention_logits = tf.matmul(q, k_hat, transpose_b=True)

        
    scaled_attention_logits = tf.matmul(q, k_hat, transpose_b=True)/ tau_1
    qk_values = scaled_attention_logits
    qk_values=scaled_attention_logits
    if mask_format == 'Q':
        print('[INFO] Masking Query tokens only')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp = tf.transpose(mask_rshp, [0,1,2])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += (mask_rshp*m_alpha)
    
    if mask_format == 'QK':
        print('[INFO] Masking Query and Key tokens')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp += tf.transpose(mask_rshp, [0,1,2])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += mask_rshp*m_alpha

    scaled_attention_logits = scaled_attention_logits/tau_2
        # softmax is normalized on the last axis (seq_len_k) so that the scores add up to 1.
    attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1, name='MaskedSoftMax')  # (..., seq_len_q, seq_len_k)
    output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

        
    #attention_weights_dist = tfp.distributions.RelaxedOneHotCategorical(tau_2,logits=scaled_attention_logits)
    #attention_weights = attention_weights_dist.sample()
    #output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

    return output, attention_weights, qk_values

def dp_temp_herq_scaled_dot_product_attention(q, k, v, mask, m_alpha, centroid, dp, mask_format='QK',tau_1=1,tau_2=2):
    print('H-MC-ATT_DP', tau_1,tau_2)

    k_c = tf.matmul(k,centroid)
    k_c = k_c/tau_1
    a_c = tf.nn.softmax(k_c, axis=-1, name='MaskedSoftMax1')
    #a_c = tfp.distributions.RelaxedOneHotCategorical(tau_1,logits=k_c)
   # a_c = a_c.sample()
    drop = dp(a_c)
    k_hat = tf.matmul(drop, centroid, transpose_b=True)
    scaled_attention_logits = tf.matmul(q, k_hat, transpose_b=True)

        
    scaled_attention_logits = tf.matmul(q, k_hat, transpose_b=True)/ tau_1
    qk_values = scaled_attention_logits
    qk_values=scaled_attention_logits
    if mask_format == 'Q':
        print('[INFO] Masking Query tokens only')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp = tf.transpose(mask_rshp, [0,1,2])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += (mask_rshp*m_alpha)
    
    if mask_format == 'QK':
        print('[INFO] Masking Query and Key tokens')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp += tf.transpose(mask_rshp, [0,1,2])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += mask_rshp*m_alpha

    scaled_attention_logits = scaled_attention_logits/tau_2
        # softmax is normalized on the last axis (seq_len_k) so that the scores add up to 1.
    attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1, name='MaskedSoftMax')  # (..., seq_len_q, seq_len_k)
    output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

        
    #attention_weights_dist = tfp.distributions.RelaxedOneHotCategorical(tau_2,logits=scaled_attention_logits)
    #attention_weights = attention_weights_dist.sample()
    #output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

    return output, attention_weights, qk_values


def herq_scaled_dot_product_attention(q, k, v, mask, m_alpha, centroid, mask_format='QK',tau_1=1,tau_2=2):
    print('H-MC-ATT', tau_1,tau_2)

    k_c = tf.matmul(k,centroid)
    a_c = tf.nn.softmax(k_c, axis=-1, name='MaskedSoftMax1')
    #a_c = tfp.distributions.RelaxedOneHotCategorical(tau_1,logits=k_c)
   # a_c = a_c.sample()
    k_hat = tf.matmul(a_c, centroid, transpose_b=True)
    scaled_attention_logits = tf.matmul(q, k_hat, transpose_b=True)
    qk_values=scaled_attention_logits
    if mask_format == 'Q':
        print('[INFO] Masking Query tokens only')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp = tf.transpose(mask_rshp, [0,1,2])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += (mask_rshp*m_alpha)
    
    if mask_format == 'QK':
        print('[INFO] Masking Query and Key tokens')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp += tf.transpose(mask_rshp, [0,1,2])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += mask_rshp*m_alpha

        # softmax is normalized on the last axis (seq_len_k) so that the scores add up to 1.
    attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1, name='MaskedSoftMax')  # (..., seq_len_q, seq_len_k)
    output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

        
    #attention_weights_dist = tfp.distributions.RelaxedOneHotCategorical(tau_2,logits=scaled_attention_logits)
    #attention_weights = attention_weights_dist.sample()
    #output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

    return output, attention_weights, qk_values

def herq_stochatic_scaled_dot_product_attention(q, k, v, mask, m_alpha, centroid, mask_format='QK',tau_1=1,tau_2=2):
    print('H-STO-ATT', tau_1,tau_2)

    k_c = tf.matmul(k,centroid)
    a_c = tfp.distributions.RelaxedOneHotCategorical(tau_1,logits=k_c)
    a_c = a_c.sample()
    k_hat = tf.matmul(a_c, centroid, transpose_b=True)
    scaled_attention_logits = tf.matmul(q, k_hat, transpose_b=True)
    qk_values=scaled_attention_logits
    if mask_format == 'Q':
        print('[INFO] Masking Query tokens only')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp = tf.transpose(mask_rshp, [0,1,2])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += (mask_rshp*m_alpha)
    
    if mask_format == 'QK':
        print('[INFO] Masking Query and Key tokens')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp += tf.transpose(mask_rshp, [0,1,2])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += mask_rshp*m_alpha
        
    attention_weights_dist = tfp.distributions.RelaxedOneHotCategorical(tau_2,logits=scaled_attention_logits)
    attention_weights = attention_weights_dist.sample()
    output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

    return output, attention_weights, qk_values

def scaled_dot_product_attention(q, k, v, mask, m_alpha, mask_format='QK'):
    """Calculate the attention weights.
    q, k, v must have matching leading dimensions.
    k, v must have matching penultimate dimension, i.e.: seq_len_k = seq_len_v.
    The mask has different shapes depending on its type(padding or look ahead)
    but it must be broadcastable for addition.
    Args:
    q: query shape == (..., seq_len_q, depth)
    k: key shape == (..., seq_len_k, depth)
    v: value shape == (..., seq_len_v, depth_v)
    mask: Float tensor with shape broadcastable
          to (..., seq_len_q, seq_len_k). Defaults to None.
    Returns:
    output, attention_weights
    """

    matmul_qk = tf.matmul(q, k, transpose_b=True)  # (..., seq_len_q, seq_len_k)

    # scale matmul_qk
    dk = tf.cast(tf.shape(k)[-1], tf.float32)
    
    scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
    qk_values = scaled_attention_logits
    
    print('ATTENTION', tf.math.sqrt(dk))

    if mask_format == 'Q':
        print('[INFO] Masking Query tokens only')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp = tf.transpose(mask_rshp, [0,2,1])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += (mask_rshp*m_alpha)
    
    if mask_format == 'QK':
        print('[INFO] Masking Query and Key tokens')
        steps = tf.shape(scaled_attention_logits)[2]
        mask_rshp = tf.tile(mask, [1,1,steps])
        mask_rshp += tf.transpose(mask_rshp, [0,2,1])
        mask_rshp = tf.minimum(1., mask_rshp)
        mask_rshp = tf.expand_dims(mask_rshp, 1)
        scaled_attention_logits += mask_rshp*m_alpha

    # softmax is normalized on the last axis (seq_len_k) so that the scores add up to 1.
    attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1, name='MaskedSoftMax')  # (..., seq_len_q, seq_len_k)
    output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

    return output, attention_weights, qk_values

class MultiHeadAttention(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, m_alpha, mask_format,ue_type=None, k_centroids=None, tau_1=1,tau_2=2):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.m_alpha = m_alpha
        self.head_dim = self.d_model // self.num_heads
        self.mask_format = mask_format

        assert d_model % self.num_heads == 0

        self.depth = d_model // self.num_heads # final dimension
        print('[INFO] Using masked-att with alpha = {:.2f}'.format(m_alpha))        


        self.wq = tf.keras.layers.Dense(self.d_model, name='WQ')
        self.wk = tf.keras.layers.Dense(self.d_model, name='WK')
        self.wv = tf.keras.layers.Dense(self.d_model, name='WV')
        self.dense = tf.keras.layers.Dense(self.d_model, name='MixerDense')
        self.ue_type = ue_type
        self.tau_1 = tau_1
        self.tau_2 = tau_2
        self.n_centroid= k_centroids

       
        if self.ue_type == 'h_sto_att' or  self.ue_type == 'mcdp_all_hsto' or  self.ue_type =='mcdp_all_hsto_dp':
            initializer = tf.random_uniform_initializer(minval=-0.5, maxval=0.5)
            self.centroids = tf.Variable(initializer(shape=(self.head_dim,  self.n_centroid)), trainable=True)
        #self.temperature_1 = self.add_weight(name='temperature_1', initializer=tf.constant_initializer(value=self.tau_1 ))
        #self.temperature_2 = self.add_weight(name='temperature_2', initializer=tf.constant_initializer(value=self.tau_2 ))

        if ue_type =='mcdp_all_hsto_dp' :  
            self.dropout1 = CustomDropout(0.1, activate_dropout=True)

    def split_heads(self, x, batch_size, name='qkv'):
        """Split the last dimension into (num_heads, depth).
        Transpose the result such that the shape is (batch_size, num_heads, seq_len, depth)
        """
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3], name=name)

    def call(self, x,  training, mask=None):
        batch_size = tf.shape(x)[0]


        
        q = self.wq(x)  # (batch_size, seq_len, d_model)
        k = self.wk(x)  # (batch_size, seq_len, d_model)
        v = self.wv(x)  # (batch_size, seq_len, d_model)

        q = self.split_heads(q, batch_size, name='Q')  # (batch_size, num_heads, seq_len_q, depth)
        k = self.split_heads(k, batch_size, name='K')  # (batch_size, num_heads, seq_len_k, depth)
        v = self.split_heads(v, batch_size, name='V')  # (batch_size, num_heads, seq_len_v, depth)

        # scaled_attention.shape == (batch_size, num_heads, seq_len_q, depth)
        # attention_weights.shape == (batch_size, num_heads, seq_len_q, seq_len_k)
        if self.ue_type == 'sto_att':
            scaled_attention, attention_weights, qk_values = stochatic_scaled_dot_product_attention(q, k, v, 
																		mask=mask,
																		m_alpha=self.m_alpha,
																		mask_format=self.mask_format,
                                                                        tau_1=self.tau_1 )            
        elif self.ue_type == 'h_sto_att':
            scaled_attention, attention_weights, qk_values = herq_stochatic_scaled_dot_product_attention(q, k, v, 
																		mask=mask,
																		m_alpha=self.m_alpha,
																		mask_format=self.mask_format,
                                                                        centroid= self.centroids,
                                                                        tau_1=self.tau_1 ,
                                                                        tau_2=self.tau_2 )
        elif self.ue_type == 'mcdp_all_hsto':
            scaled_attention, attention_weights, qk_values = temp_herq_scaled_dot_product_attention(q, k, v, 
																		mask=mask,
																		m_alpha=self.m_alpha,
																		mask_format=self.mask_format,
                                                                        centroid= self.centroids,
                                                                        tau_1=self.tau_1 ,
                                                                        tau_2=self.tau_2 )
        elif self.ue_type == 'mcdp_all_hsto_dp':
            scaled_attention, attention_weights, qk_values = dp_temp_herq_scaled_dot_product_attention(q, k, v, 
																		mask=mask,
																		m_alpha=self.m_alpha,
																		mask_format=self.mask_format,
                                                                        centroid= self.centroids,
                                                                        dp=self.dropout1,
                                                                        tau_1=self.tau_1 ,
                                                                        tau_2=self.tau_2 )
        else:
            scaled_attention, attention_weights, qk_values = scaled_dot_product_attention(q, k, v, 
																		mask=mask,
																		m_alpha=self.m_alpha,
																		mask_format=self.mask_format)
        

        scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])  # (batch_size, seq_len_q, num_heads, depth)

        concat_attention = tf.reshape(scaled_attention,
                                        (batch_size, -1, self.d_model))  # (batch_size, seq_len_q, d_model)

        output = self.dense(concat_attention)  # (batch_size, seq_len_q, d_model)

        return output,  attention_weights, qk_values 

class RegLayer(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reg_layer = Dense(1, name='reconstruction')
        self.bn_0 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
    
    def call(self, inputs, training):
        x = self.bn_0(inputs, training=training)
        x = self.reg_layer(x)
        return x
    
def point_wise_feed_forward_network(d_model, dff):
    return tf.keras.Sequential([
			tf.keras.layers.Dense(dff, activation='tanh'),  # (batch_size, seq_len, dff)
        	tf.keras.layers.Dense(d_model)  # (batch_size, seq_len, d_model)
			])

class EncoderLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, rate=0.1, use_leak=False, m_alpha=1., mask_format='QK', 
                 ue_type=None, k_centroids=None, tau_1=1,tau_2=2, **kwargs):
        super(EncoderLayer, self).__init__(**kwargs)

        self.mha = MultiHeadAttention(d_model, num_heads, m_alpha, mask_format,ue_type=ue_type, k_centroids=k_centroids, tau_1=tau_1,tau_2=tau_2)
        self.ffn = point_wise_feed_forward_network(d_model, dff)

        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        self.use_leak = use_leak
        self.ue_type = ue_type
        if use_leak:
            self.reshape_leak_1 = tf.keras.layers.Dense(d_model)
            self.reshape_leak_2 = tf.keras.layers.Dense(d_model)

        if ue_type == 'mcdp_all' or  self.ue_type == 'mcdp_all_hsto' or  self.ue_type == 'mcdp_all_hsto_dp' :  
            self.dropout1 = CustomDropout(rate, activate_dropout=True)
            self.dropout2 = CustomDropout(rate, activate_dropout=True)
        else: 
            self.dropout1 = tf.keras.layers.Dropout(rate)
            self.dropout2 = tf.keras.layers.Dropout(rate)

    def call(self, x, training, mask=None,return_weights=False):
        
        attn_output, att_weights, qk_values = self.mha(x, training=training, mask=mask)  # (batch_size, input_seq_len, d_model)
        
        if self.ue_type:  attn_output = self.dropout1(attn_output)
        else: attn_output = self.dropout1(attn_output, training=training)

        if self.use_leak:
            out1 = self.layernorm1(self.reshape_leak_1(x) + attn_output)  # (batch_size, input_seq_len, d_model)
        else:
            out1 = self.layernorm1(attn_output)

        ffn_output = self.ffn(out1)  # (batch_size, input_seq_len, d_model)
        
        if self.ue_type:  ffn_output = self.dropout2(ffn_output)
        else: ffn_output = self.dropout2(ffn_output, training=training)
        

        if self.use_leak:
            out2 = self.layernorm2(self.reshape_leak_2(out1) + ffn_output) # (batch_size, input_seq_len, d_model)
        else:
            out2 = self.layernorm2(ffn_output)

        if return_weights: 
            return out2, att_weights, qk_values
        return out2

class Encoder(tf.keras.layers.Layer):
    def __init__(self, num_layers, d_model, num_heads, dff,
                 base=10000, rate=0.1, use_leak=False, m_alpha=1., mask_format='QK',
                 ue_type=None, k_centroids=None, tau_1=1,tau_2=2,  use_cls_token=False, **kwargs):
        super(Encoder, self).__init__(**kwargs)

        self.d_model = d_model
        self.num_layers = num_layers
        self.base = base
        self.ue_type= ue_type
        self.inp_transform  = tf.keras.layers.Dense(self.d_model, name='inp_transform')
        
        self.enc_layers = [EncoderLayer(d_model, num_heads, dff, rate, use_leak, m_alpha, mask_format, 
                                                ue_type=ue_type, k_centroids=k_centroids, tau_1=tau_1,tau_2=tau_2 )
                            for _ in range(num_layers)]
        
        if ue_type == 'mcdp_all' or  self.ue_type == 'mcdp_all_hsto' or  self.ue_type == 'mcdp_all_hsto':  
            print('ue_type',ue_type)
            self.dropout = CustomDropout(rate, activate_dropout=True)
        else: self.dropout = tf.keras.layers.Dropout(rate)

        self.use_cls_token =use_cls_token
        if self.use_cls_token:
            self.cls_token = CLSTokenLayer(self.d_model)




    def call(self, data, training=False,return_weights=True ):

        # adding embedding and position encoding.
        x_pe = positional_encoding(data['times'], self.d_model, mjd=True)

        x_transformed = self.inp_transform(data['input'])
        transformed_input = x_transformed + x_pe

        if self.use_cls_token:
            transformed_input = self.cls_token(transformed_input)
            data['mask_in'] = self.cls_token.add_mask_token(inputs=transformed_input, mask=data['mask_in'])

       
        if self.ue_type:  x = self.dropout(transformed_input)
        else: x = self.dropout(transformed_input, training=training)

        for i in range(self.num_layers):
            if return_weights:
                x, w, qkvalues =  self.enc_layers[i](x, training=training, 
                                                     mask=data['mask_in'], 
                                                     return_weights=True)
            else:
                x =  self.enc_layers[i](x, training=training, mask=data['mask_in'])
    
        return   x, w, qkvalues # (batch_size, input_seq_len, d_model)
    
def build_input(length):
    serie  = Input(shape=(length, 1),
                  batch_size=None,
                  name='input')
    times  = Input(shape=(length, 1),
                  batch_size=None,
                  name='times')
    mask   = Input(shape=(length, 1),
                  batch_size=None,
                  name='mask')

    return {'input':serie,
            'mask_in':mask,
            'times':times}

def get_ASTROMER(num_layers=2,
                 d_model=200,
                 num_heads=2,
                 dff=256,
                 base=10000,
                 rate=0.1,
                 use_leak=False,
                 maxlen=100,
                 batch_size=None,
                 m_alpha=1,
                 mask_format='QK',
                 ue_type=None,
                 k_centroids=None,
                 tau_1=None,
                 tau_2=None,
                 use_cls_token=False):

    placeholder = build_input(maxlen)
    if use_cls_token: 
        print('es trueeee', use_cls_token)
        maxlen=maxlen+1

    encoder = Encoder(num_layers,
                      d_model,
                      num_heads,
                      dff,
                      base=base,
                      rate=rate,
                      use_leak=False,
                      name='encoder',
                      m_alpha=m_alpha,
                      mask_format=mask_format,
                      ue_type=ue_type,
                      k_centroids=k_centroids,
                      tau_1=tau_1,
                      tau_2=tau_2,
                      use_cls_token=use_cls_token)

    x, w, qk = encoder(placeholder)

    x = RegLayer(name='regression')(x)

    return CustomModel(inputs=placeholder, outputs=x, use_cls_token=use_cls_token, name="ASTROMER")


### KERAS MODEL 
class CustomModel(Model):
    def __init__(self, use_cls_token, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_cls_token = use_cls_token

    def train_step(self, data):
        x, y = data

        with tf.GradientTape() as tape:
            x_pred = self(x, training=True)
            rmse = custom_rmse(y_true=y['target'],
                              y_pred=x_pred,
                              mask=y['mask_out'],
                              use_cls_token=self.use_cls_token )
            r2_value = custom_r2(y['target'], x_pred, y['mask_out'], use_cls_token=self.use_cls_token)

        grads = tape.gradient(rmse, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        return {'loss': rmse, 'r_square':r2_value, 'rmse':rmse}

    def test_step(self, data):
        x, y = data
        x_pred = self(x, training=False)
        rmse = custom_rmse(y_true=y['target'],
                          y_pred=x_pred,
                          mask=y['mask_out'],
                        use_cls_token=self.use_cls_token)
        r2_value = custom_r2(y['target'], x_pred, y['mask_out'], use_cls_token=self.use_cls_token)
        return {'loss': rmse, 'r_square':r2_value, 'rmse':rmse}
    
    def predict_step(self, data):
        x, y = data
        x_pred = self(x, training=False)
        
        return {'reconstruction': x_pred, 
                'magnitudes': y['target'],
                'times': x['times'],
                'probed_mask': y['mask_out']}