import tensorflow as tf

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
        
    # inf_diag = tf.linalg.diag(tf.ones(tf.shape(k)[2]))*-1e9
    # scaled_attention_logits+=inf_diag

    # softmax is normalized on the last axis (seq_len_k) so that the scores add up to 1.
    attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1, name='MaskedSoftMax')  # (..., seq_len_q, seq_len_k)
    output = tf.matmul(attention_weights, v, name='Z')  # (..., seq_len_q, depth_v)

    return output, attention_weights, qk_values


class HeadAttentionMulti(tf.keras.layers.Layer):
	def __init__(self, head_dim, num_heads, m_alpha, mask_format, lora=False):
		super(HeadAttentionMulti, self).__init__()
		self.num_heads   = num_heads
		self.head_dim    = head_dim
		self.mask_format = mask_format
		self.m_alpha     = m_alpha
		self.d_model     = self.num_heads * self.head_dim
		self.depth       = self.d_model // self.num_heads # final dimension

		self.r =1
		self.lora_alpha = 0.01
		self.lora_scaling = self.lora_alpha / self.r

		self.LoRA = lora
		print('LoRA se activo', self.LoRA)
		if self.LoRA:
			self.wq = tf.keras.layers.Dense(self.d_model, name='WQ', trainable=False)
			self.wk = tf.keras.layers.Dense(self.d_model, name='WK', trainable=False)
			self.wv = tf.keras.layers.Dense(self.d_model, name='WV', trainable=False)
			self.dense = tf.keras.layers.Dense(self.d_model, name='attmerge', trainable=False)

			self.lora_A_q = self.add_weight(shape=(self.d_model, self.r), trainable=True, name='lora_A_q')
			self.lora_B_q = self.add_weight(shape=(self.r, self.d_model), trainable=True, name='lora_B_q')
			self.lora_A_k = self.add_weight(shape=(self.d_model, self.r), trainable=True, name='lora_A_k')
			self.lora_B_k = self.add_weight(shape=(self.r, self.d_model), trainable=True, name='lora_B_k')
			self.lora_A_v = self.add_weight(shape=(self.d_model, self.r), trainable=True, name='lora_A_v')
			self.lora_B_v = self.add_weight(shape=(self.r, self.d_model), trainable=True, name='lora_B_v')	
		else:
			self.wq = tf.keras.layers.Dense(self.d_model, name='WQ')
			self.wk = tf.keras.layers.Dense(self.d_model, name='WK')
			self.wv = tf.keras.layers.Dense(self.d_model, name='WV')
			self.dense = tf.keras.layers.Dense(self.d_model, name='attmerge')



	def split_heads(self, x, batch_size, name='qkv'):
		"""Split the last dimension into (num_heads, depth).
		Transpose the result such that the shape is (batch_size, num_heads, seq_len, depth)
		"""
		x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
		return tf.transpose(x, perm=[0, 2, 1, 3], name=name)

	def call(self, x, training, mask=None):
		batch_size = tf.shape(x)[0]

		if self.LoRA:
			q = self.wq(x) + self.lora_scaling * tf.matmul(x, self.lora_A_q @ self.lora_B_q)  # LoRA update for Q
			k = self.wk(x) + self.lora_scaling * tf.matmul(x, self.lora_A_k @ self.lora_B_k)  # LoRA update for K
			v = self.wv(x) + self.lora_scaling * tf.matmul(x, self.lora_A_v @ self.lora_B_v)  # LoRA update for V
		else:
			q = self.wq(x)  # (batch_size, seq_len, d_model)
			k = self.wk(x)  # (batch_size, seq_len, d_model)
			v = self.wv(x)  # (batch_size, seq_len, d_model)

		q = self.split_heads(q, batch_size, name='Q')  # (batch_size, num_heads, seq_len_q, depth)
		k = self.split_heads(k, batch_size, name='K')  # (batch_size, num_heads, seq_len_k, depth)
		v = self.split_heads(v, batch_size, name='V')  # (batch_size, num_heads, seq_len_v, depth)

		# scaled_attention.shape == (batch_size, num_heads, seq_len_q, depth)
		# attention_weights.shape == (batch_size, num_heads, seq_len_q, seq_len_k)
		scaled_attention, attention_weights, qk_values = scaled_dot_product_attention(q, k, v, 
																		mask=mask,
																		m_alpha=self.m_alpha,
																		mask_format=self.mask_format)

		scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])  # (batch_size, seq_len_q, num_heads, depth)

		concat_attention = tf.reshape(scaled_attention,
										(batch_size, -1, self.d_model))  # (batch_size, seq_len_q, d_model)

		output = self.dense(concat_attention)  # (batch_size, seq_len_q, d_model)
		
		return output, attention_weights, qk_values 

	def get_config(self):
		config = super().get_config()
		config.update({
			"head_dim": self.head_dim,
			"num_heads": self.num_heads,
		})
		return config

	def get_config(self):
		base_config = super().get_config()
		config = {
			"head_dim": self.head_dim,
			"num_heads": self.num_heads,
		}
		return {**base_config, **config}