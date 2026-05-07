"""
DDPG training runner – called as subprocess by the dashboard backend.
Outputs one JSON line per episode to stdout.
"""
import argparse, json, os, sys

parser = argparse.ArgumentParser()
parser.add_argument('--data',     required=True)
parser.add_argument('--episodes', type=int, default=100)
parser.add_argument('--parent',   required=True)
args = parser.parse_args()

# ── point imports at the project root ──────────────────────────────────────
sys.path.insert(0, args.parent)
os.chdir(args.parent)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
tf.logging.set_verbosity(tf.logging.ERROR)

from Camry_model_new import Camry_model
from Priority_Replay import Memory

# ── hyper-params (match original) ─────────────────────────────────────────
LR_A             = 0.001
LR_C             = 0.001
GAMMA            = 0.9
TAU              = 0.01
MEMORY_CAPACITY  = 10000
BATCH_SIZE       = 64
MAX_EPISODES     = args.episodes

np.random.seed(1)
tf.set_random_seed(1)


class DDPG:
    def __init__(self, a_dim, s_dim, a_bound):
        self.memory = Memory(capacity=MEMORY_CAPACITY)
        self.pointer = 0
        self.a_dim, self.s_dim, self.a_bound = a_dim, s_dim, a_bound
        self.sess = tf.Session(config=tf.ConfigProto(
            log_device_placement=False,
            allow_soft_placement=True,
        ))

        self.S  = tf.placeholder(tf.float32, [None, s_dim], 's')
        self.S_ = tf.placeholder(tf.float32, [None, s_dim], 's_')
        self.R  = tf.placeholder(tf.float32, [None, 1],     'r')
        self.W  = tf.placeholder(tf.float32, [None, 1],     'ISWeights')

        with tf.variable_scope('Actor'):
            self.a = self._actor(self.S,  'eval',   True)
            a_     = self._actor(self.S_, 'target', False)
        with tf.variable_scope('Critic'):
            q  = self._critic(self.S,  self.a, 'eval',   True)
            q_ = self._critic(self.S_, a_,     'target', False)

        ae = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, 'Actor/eval')
        at = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, 'Actor/target')
        ce = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, 'Critic/eval')
        ct = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, 'Critic/target')

        self.soft = [[tf.assign(ta, (1-TAU)*ta + TAU*ea), tf.assign(tc, (1-TAU)*tc + TAU*ec)]
                     for ta, ea, tc, ec in zip(at, ae, ct, ce)]

        q_tgt           = self.R + GAMMA * q_
        td_err          = tf.losses.mean_squared_error(q_tgt, q)
        self.td_err_abs = tf.abs(q_tgt - q) * self.W
        self.c_train    = tf.train.AdamOptimizer(LR_C).minimize(td_err * self.W, var_list=ce)
        self.a_train    = tf.train.AdamOptimizer(LR_A).minimize(tf.reduce_mean(q),  var_list=ae)

        self.sess.run(tf.global_variables_initializer())
        os.makedirs('Checkpoints/Camry', exist_ok=True)
        self.saver = tf.train.Saver(max_to_keep=MAX_EPISODES)

    def act(self, s):
        return self.sess.run(self.a, {self.S: s[np.newaxis, :]})[0]

    def learn(self):
        self.sess.run(self.soft)
        idx, bt, iw = self.memory.sample(BATCH_SIZE)
        bs, ba = bt[:, :self.s_dim], bt[:, self.s_dim:self.s_dim+self.a_dim]
        br, bs_ = bt[:, -self.s_dim-1:-self.s_dim], bt[:, -self.s_dim:]
        self.sess.run(self.a_train, {self.S: bs})
        self.sess.run(self.c_train, {self.S: bs, self.a: ba, self.R: br, self.S_: bs_, self.W: iw})
        abs_td = self.sess.run(self.td_err_abs, {self.S: bs, self.a: ba, self.R: br, self.S_: bs_, self.W: iw})
        self.memory.batch_update(idx, abs_td)

    def store(self, s, a, r, s_):
        self.memory.store(np.hstack((s, a, [r], s_)))
        self.pointer += 1

    def save(self, step):
        self.saver.save(self.sess, 'Checkpoints/Camry/save_net.ckpt', global_step=step)

    def _actor(self, x, scope, train):
        with tf.variable_scope(scope):
            for units, name in ((200,'l1'), (100,'l2'), (50,'l3')):
                x = tf.layers.dense(x, units, tf.nn.relu, name=name, trainable=train)
            a = tf.layers.dense(x, self.a_dim, tf.nn.sigmoid, name='a', trainable=train)
            return tf.multiply(a, self.a_bound, name='scaled')

    def _critic(self, s, a, scope, train):
        with tf.variable_scope(scope):
            n1, n2, n3 = 200, 100, 50
            w1s = tf.get_variable('w1s', [self.s_dim, n1], trainable=train)
            w1a = tf.get_variable('w1a', [self.a_dim, n1], trainable=train)
            b1  = tf.get_variable('b1',  [1, n1],          trainable=train)
            w2  = tf.get_variable('w2',  [n1, n2],         trainable=train)
            b2  = tf.get_variable('b2',  [1, n2],          trainable=train)
            w3  = tf.get_variable('w3',  [n2, n3],         trainable=train)
            b3  = tf.get_variable('b3',  [1, n3],          trainable=train)
            net = tf.nn.relu(tf.matmul(s, w1s) + tf.matmul(a, w1a) + b1)
            net = tf.nn.relu(tf.matmul(net, w2) + b2)
            net = tf.nn.relu(tf.matmul(net, w3) + b3)
            return tf.layers.dense(net, 1, trainable=train)


# ── load driving cycle ─────────────────────────────────────────────────────
_bdc       = np.genfromtxt(args.data, delimiter=',', skip_header=1)
spd_arr    = _bdc[:, 1].reshape(1, -1)   # (1, T)
accel_arr  = np.zeros_like(spd_arr)
accel_arr[:, 1:] = np.diff(spd_arr, axis=1)
total_km   = float(np.sum(spd_arr)) / 1000.0

agent  = DDPG(1, 3, 1)
camry  = Camry_model()
var    = 2.0
total_step = 0

for ep in range(MAX_EPISODES):
    SOC = SOC0 = 0.65
    ep_r = ep_r_all = 0.0
    soc_hist = []

    spd = spd_arr[:, 0];  acc = accel_arr[:, 0]
    s   = np.array([float(spd)/33.4, (float(acc)+1.5)/3.0, SOC], dtype=np.float32)

    for j in range(spd_arr.shape[1] - 1):
        action      = agent.act(s)
        a_noisy     = np.clip(np.random.laplace(action, var), 0, 1)
        Eng_pwr_opt = float(a_noisy[0]) * 131000.0

        out, cost, _ = camry.run(spd, acc, Eng_pwr_opt, SOC)
        SOC_new  = float(out['SOC'])
        cost     = float(cost)
        r        = cost
        ep_r    += r

        soc_hist.append(SOC_new)

        if SOC_new < 0.6 or SOC_new > 0.85:
            r = 350.0 * (0.6 - SOC_new)**2 + cost

        spd = spd_arr[:, j+1]
        acc = accel_arr[:, j+1]
        s_  = np.array([float(spd)/33.4, (float(acc)+1.5)/3.0, SOC_new], dtype=np.float32)

        agent.store(s, a_noisy, r, s_)
        if total_step > MEMORY_CAPACITY:
            var *= 0.99993
            agent.learn()

        s          = s_
        ep_r_all  += r
        total_step += 1
        SOC        = SOC_new

    cost_eng  = ep_r / 0.72 / 1000.0
    cost_eng += (SOC < SOC0) * (SOC0 - SOC) * (201.6 * 6.5) * 3600 / 42600000 / 0.72
    fuel_100  = cost_eng * (100.0 / total_km)
    mean_r    = ep_r_all / spd_arr.shape[1]

    msg = {
        'type':        'episode',
        'episode':     ep,
        'fuel_100km':  round(fuel_100, 4),
        'soc_final':   round(soc_hist[-1] if soc_hist else SOC, 4),
        'mean_reward': round(mean_r, 5),
        'exploration': round(var, 4),
    }
    print(json.dumps(msg), flush=True)

    agent.save(ep + 1)
