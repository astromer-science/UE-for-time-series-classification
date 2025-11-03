import tensorflow as tf
import numpy as np

class NegativeCustomInitializer(tf.keras.initializers.Initializer):
    def __init__(self, mean=0.0, stddev=1.0, d_model=512):
        self.mean = mean
        self.stddev = stddev / tf.sqrt(float(d_model))
        self.d_model = d_model

    def __call__(self, shape, dtype=None):
        original_values = tf.random.normal(shape, mean=self.mean, stddev=self.stddev, dtype=dtype)
        return -original_values

    def get_config(self):
        return {"mean": self.mean, "stddev": self.stddev * tf.sqrt(float(self.d_model)), "d_model": self.d_model}

class SelectiveInitializer(tf.keras.initializers.Initializer):
    def __init__(self, initializers, partitions, **kwargs):
        super().__init__(**kwargs)
        self.initializers = initializers
        self.partitions = partitions

    def __call__(self, shape, dtype=None):
        partitioned_weights = []
        start = 0
        for idx, initializer in enumerate(self.initializers):
            partition_size = self.partitions[idx]
            end = start + partition_size
            part_shape = (shape[0], partition_size) if len(shape) == 2 else (partition_size,)
            weight_part = initializer(part_shape, dtype)
            partitioned_weights.append(weight_part)
            start = end
        return tf.concat(partitioned_weights, axis=-1)

    def get_config(self):
        return {
            "initializers": [initializer.get_config() for initializer in self.initializers],
            "partitions": self.partitions,
        }
class SharedSVDInitializer:
    def __init__(self, mean=0.0, stddev=1.0, d_model=512, alpha=0.5, beta=-0.5, reduce=False):
        self.mean = mean
        self.stddev = stddev / tf.sqrt(float(d_model))
        self.d_model = d_model
        self.alpha = alpha
        self.beta = beta
        self.reduced =reduce
        # Removed self.is_initialized flag

    def get_weight(self, shape, dtype=None):
        print('Z_shape', shape)
        Z = tf.random.normal(shape, mean=self.mean, stddev=self.stddev, dtype=dtype)
        scaled_matrix = self.alpha * Z + self.beta * tf.eye(shape[0], shape[1], dtype=dtype)
        s, u, v = tf.linalg.svd(scaled_matrix, full_matrices=False)
        sigma_sqrt = tf.linalg.diag(tf.sqrt(s))
        Wq = u @ sigma_sqrt
        Wk = v @ sigma_sqrt
        Wv = u @ tf.linalg.diag(s)
        if self.reduced: 
            k = 64
            Wq = u[:, :k] @ tf.linalg.diag(s[:k]) ** 0.5
            Wk =   v[:, :k] @ tf.linalg.diag(s[:k]) ** 0.5
        return Wq, Wk, Wv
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
    def __init__(self, head_dim, num_heads, m_alpha, mask_format, lora=False, init_weights=None):
        super(HeadAttentionMulti, self).__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.mask_format = mask_format
        self.m_alpha = m_alpha
        self.d_model = self.num_heads * self.head_dim
        self.depth = self.d_model // self.num_heads

        self.r = 1
        self.lora_alpha = 0.01
        self.lora_scaling = self.lora_alpha / self.r

        self.LoRA = lora
        print('Lora',lora)
        self.init_weights = init_weights

    def build(self, input_shape):
        
        trainable_layers =True
        if self.LoRA:
            
            trainable_layers = False
            self.lora_A_q = self.add_weight(shape=(self.d_model, self.r), trainable=True, name='lora_A_q')
            self.lora_B_q = self.add_weight(shape=(self.r, self.d_model), trainable=True, name='lora_B_q')
            self.lora_A_k = self.add_weight(shape=(self.d_model, self.r), trainable=True, name='lora_A_k')
            self.lora_B_k = self.add_weight(shape=(self.r, self.d_model), trainable=True, name='lora_B_k')
            self.lora_A_v = self.add_weight(shape=(self.d_model, self.r), trainable=True, name='lora_A_v')
            self.lora_B_v = self.add_weight(shape=(self.r, self.d_model), trainable=True, name='lora_B_v')	

        # Setup weights/initializers depending on the init_weights parameter
        if self.init_weights == 'Wqkv_normal':
            initializer_q = tf.keras.initializers.RandomNormal(mean=0.0, stddev=(1 / tf.sqrt(float(self.head_dim))))
            initializer_k = initializer_q
            initializer_v = tf.keras.initializers.RandomNormal(mean=0.0, stddev=(1 / tf.sqrt(float(self.d_model))))
            initializer_d = NegativeCustomInitializer(mean=0.0, stddev=(1 / tf.sqrt(float(self.d_model))), d_model=self.d_model)
        if self.init_weights == 'Wqkv_svd':
            all_wk, all_wq = [], [] 
            for i in range(self.num_heads):
                #head_shape = (input_shape[-1], self.head_dim)
                Wq_head, Wk_head, _ = SharedSVDInitializer(mean=0.0, stddev=(1 / tf.sqrt(float(self.head_dim))), d_model=self.head_dim, alpha=0.4, beta=0.4, reduce=True).get_weight(shape=(input_shape[-1],input_shape[-1]), dtype=self.dtype)
                all_wk.append(Wk_head)
                all_wq.append(Wq_head)
                #self.wq[:, i*self.head_dim:(i+1)*self.head_dim].assign(Wq_head)
                #self.wk[:, i*self.head_dim:(i+1)*self.head_dim].assign(Wk_head)
            wk_combined = tf.concat(all_wk, axis=1) 
            wq_combined = tf.concat(all_wq, axis=1) 
            print('wk_combined.shape',wk_combined.shape, input_shape, np.array(all_wk).shape)

            _, Wd, Wv = SharedSVDInitializer(mean=0.0, stddev=(1 / tf.sqrt(float(self.d_model))), d_model=self.d_model, alpha=0.7, beta=0.7).get_weight(shape=(input_shape[-1],input_shape[-1]), dtype=self.dtype)
            #self.q = tf.keras.layers.Dense(self.d_model, name='WQ', trainable=False)
            #print('q_shouldb',np.array(self.q.get_weights()[0]).shape)
            print('wv_combined.shape',Wv.shape)
            initializer_k=tf.keras.initializers.Constant(wk_combined)
            initializer_q=tf.keras.initializers.Constant(wq_combined)
            initializer_v=tf.keras.initializers.Constant(Wv)
            initializer_d=tf.keras.initializers.Constant(Wd)
        else:
            initializer_q = 'glorot_uniform'  # Default initializer
            initializer_k = 'glorot_uniform'  # Default initializer
            initializer_d = 'glorot_uniform'  # Default initializer
            initializer_v = 'glorot_uniform'  # Default initializer
        print(input_shape)
        self.wq = self.add_weight(shape=(input_shape[-1], self.d_model), initializer=initializer_q, trainable=trainable_layers,name='WQ')
        self.wk = self.add_weight(shape=(input_shape[-1], self.d_model), initializer=initializer_k, trainable=trainable_layers,name='WK')
        self.wv = self.add_weight(shape=(input_shape[-1], self.d_model), initializer=initializer_v, trainable=trainable_layers,name='WV')
        self.dense = self.add_weight(shape=(self.d_model, self.d_model), initializer=initializer_d, trainable=trainable_layers,name='attmerge')

        super(HeadAttentionMulti, self).build(input_shape)
    def split_heads(self, x, batch_size, name='qkv'):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3], name=name)
    
    def call(self, x, training, mask=None):
        batch_size = tf.shape(x)[0]
        if self.LoRA:
            q = tf.matmul(x, self.wq) + self.lora_scaling * tf.matmul(x, self.lora_A_q @ self.lora_B_q)  # LoRA update for Q
            k = tf.matmul(x, self.wk) + self.lora_scaling * tf.matmul(x, self.lora_A_k @ self.lora_B_k)  # LoRA update for K
            v = tf.matmul(x, self.wv) + self.lora_scaling * tf.matmul(x, self.lora_A_v @ self.lora_B_v)  # LoRA update for V
        else:
            q = tf.matmul(x, self.wq)   # (batch_size, seq_len, d_model)
            k = tf.matmul(x, self.wk)  # (batch_size, seq_len, d_model)
            v = tf.matmul(x, self.wv)  # (batch_size, seq_len, d_model)

        q = self.split_heads(q, batch_size, name='Q')  # (batch_size, num_heads, seq_len_q, depth)
        k = self.split_heads(k, batch_size, name='K')  # (batch_size, num_heads, seq_len_k, depth)
        v = self.split_heads(v, batch_size, name='V')  # (batch_size, num_heads, seq_len_v, depth)
        
        scaled_attention, attention_weights, qk_values = scaled_dot_product_attention(q, k, v, 
																		mask=mask,
																		m_alpha=self.m_alpha,
																		mask_format=self.mask_format)
        scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])  # (batch_size, seq_len_q, num_heads, depth)
        concat_attention = tf.reshape(scaled_attention,
										(batch_size, -1, self.d_model))  # (batch_size, seq_len_q, d_model)
        output = tf.matmul(concat_attention, self.dense)
        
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


#class HeadAttentionMulti(tf.keras.layers.Layer):
#	def __init__(self, head_dim, num_heads, m_alpha, mask_format, lora=False, init_weights=None):
#		super(HeadAttentionMulti, self).__init__()
#		self.num_heads   = num_heads
#		self.head_dim    = head_dim
#		self.mask_format = mask_format
#		self.m_alpha     = m_alpha
#		self.d_model     = self.num_heads * self.head_dim
#		self.depth       = self.d_model // self.num_heads # final dimension
#
#		self.r =1
#		self.lora_alpha = 0.01
#		self.lora_scaling = self.lora_alpha / self.r
#
#		self.LoRA = lora
#		if self.LoRA:
#			print('LoRA se activo', self.LoRA)
#			self.wq = tf.keras.layers.Dense(self.d_model, name='WQ', trainable=False)
#			self.wk = tf.keras.layers.Dense(self.d_model, name='WK', trainable=False)
#			self.wv = tf.keras.layers.Dense(self.d_model, name='WV', trainable=False)
#			self.dense = tf.keras.layers.Dense(self.d_model, name='attmerge', trainable=False)
#
#			self.lora_A_q = self.add_weight(shape=(self.d_model, self.r), trainable=True, name='lora_A_q')
#			self.lora_B_q = self.add_weight(shape=(self.r, self.d_model), trainable=True, name='lora_B_q')
#			self.lora_A_k = self.add_weight(shape=(self.d_model, self.r), trainable=True, name='lora_A_k')
#			self.lora_B_k = self.add_weight(shape=(self.r, self.d_model), trainable=True, name='lora_B_k')
#			self.lora_A_v = self.add_weight(shape=(self.d_model, self.r), trainable=True, name='lora_A_v')
#			self.lora_B_v = self.add_weight(shape=(self.r, self.d_model), trainable=True, name='lora_B_v')	
#		
#		if init_weights=='Wqkv_normal':
#			print('Wqkv_normal')
#			initializer = tf.keras.initializers.RandomNormal(mean=0.0, stddev=(1 / tf.sqrt(float(head_dim))))
#				
#			#self.wq = tf.keras.layers.Dense(self.d_model, name='WQ', kernel_initializer=initializer)
#			#self.wk = tf.keras.layers.Dense(self.d_model, name='WK', kernel_initializer=initializer)
#			initializer = tf.keras.initializers.RandomNormal(mean=0.0, stddev=(1 / tf.sqrt(float(self.d_model))))
#			negative_initializer = NegativeCustomInitializer(mean=0.0, stddev=(1 / tf.sqrt(float(self.d_model))), d_model=self.d_model)
#
#			self.wv = tf.keras.layers.Dense(self.d_model, name='WV', kernel_initializer=initializer)
#			self.dense = tf.keras.layers.Dense(self.d_model, name='attmerge', kernel_initializer=negative_initializer)
#		elif init_weights=='Wqkv_sv':
#			initializer = tf.keras.initializers.RandomNormal(mean=0.0, stddev=(1 / tf.sqrt(float(head_dim))))
#			
#			self.wq = tf.keras.layers.Dense(self.d_model, name='WQ', kernel_initializer=initializer)
#			self.wk = tf.keras.layers.Dense(self.d_model, name='WK', kernel_initializer=initializer)
#			initializer = tf.keras.initializers.RandomNormal(mean=0.0, stddev=(1 / tf.sqrt(float(self.d_model))))
#			negative_initializer = NegativeCustomInitializer(mean=0.0, stddev=(1 / tf.sqrt(float(self.d_model))), d_model=self.d_model)
#
#			self.wv = tf.keras.layers.Dense(self.d_model, name='WV', kernel_initializer=initializer)
#			self.dense = tf.keras.layers.Dense(self.d_model, name='attmerge', kernel_initializer=negative_initializer)
#
#		else:
#			print('random init')	
#			self.wq = tf.keras.layers.Dense(self.d_model, name='WQ')
#			self.wk = tf.keras.layers.Dense(self.d_model, name='WK')
#			self.wv = tf.keras.layers.Dense(self.d_model, name='WV')
#			self.dense = tf.keras.layers.Dense(self.d_model, name='attmerge')
#
#
#
#	def split_heads(self, x, batch_size, name='qkv'):
#		"""Split the last dimension into (num_heads, depth).
#		Transpose the result such that the shape is (batch_size, num_heads, seq_len, depth)
#		"""
#		x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
#		return tf.transpose(x, perm=[0, 2, 1, 3], name=name)
#
#	def call(self, x, training, mask=None):
#		batch_size = tf.shape(x)[0]
#
#		if self.LoRA:
#			q = self.wq(x) + self.lora_scaling * tf.matmul(x, self.lora_A_q @ self.lora_B_q)  # LoRA update for Q
#			k = self.wk(x) + self.lora_scaling * tf.matmul(x, self.lora_A_k @ self.lora_B_k)  # LoRA update for K
#			v = self.wv(x) + self.lora_scaling * tf.matmul(x, self.lora_A_v @ self.lora_B_v)  # LoRA update for V
#		else:
#			q = self.wq(x)  # (batch_size, seq_len, d_model)
#			k = self.wk(x)  # (batch_size, seq_len, d_model)
#			v = self.wv(x)  # (batch_size, seq_len, d_model)
#
#		q = self.split_heads(q, batch_size, name='Q')  # (batch_size, num_heads, seq_len_q, depth)
#		k = self.split_heads(k, batch_size, name='K')  # (batch_size, num_heads, seq_len_k, depth)
#		v = self.split_heads(v, batch_size, name='V')  # (batch_size, num_heads, seq_len_v, depth)
#
#		# scaled_attention.shape == (batch_size, num_heads, seq_len_q, depth)
#		# attention_weights.shape == (batch_size, num_heads, seq_len_q, seq_len_k)
#		scaled_attention, attention_weights, qk_values = scaled_dot_product_attention(q, k, v, 
#																		mask=mask,
#																		m_alpha=self.m_alpha,
#																		mask_format=self.mask_format)
#
#		scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])  # (batch_size, seq_len_q, num_heads, depth)
#
#		concat_attention = tf.reshape(scaled_attention,
#										(batch_size, -1, self.d_model))  # (batch_size, seq_len_q, d_model)
#
#		output = self.dense(concat_attention)  # (batch_size, seq_len_q, d_model)
#		
#		return output, attention_weights, qk_values 
#
#	def get_config(self):
#		config = super().get_config()
#		config.update({
#			"head_dim": self.head_dim,
#			"num_heads": self.num_heads,
#		})
#		return config
#
#	def get_config(self):
#		base_config = super().get_config()
#		config = {
#			"head_dim": self.head_dim,
#			"num_heads": self.num_heads,
#		}
#		return {**base_config, **config}