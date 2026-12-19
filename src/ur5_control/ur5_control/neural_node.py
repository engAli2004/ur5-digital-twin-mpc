"""
Neural Gravity Estimator Node
Tiny MLP from scratch in NumPy - fixed backprop
Ali Nasser Aldine - Mechanical Engineering + AI
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
import numpy as np


class TinyMLP:
    def __init__(self, input_size=15, hidden1=32, hidden2=16, output_size=1):
        self.W1 = np.random.randn(input_size, hidden1) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros(hidden1)
        self.W2 = np.random.randn(hidden1, hidden2) * np.sqrt(2.0 / hidden1)
        self.b2 = np.zeros(hidden2)
        self.W3 = np.random.randn(hidden2, output_size) * np.sqrt(2.0 / hidden2)
        self.b3 = np.zeros(output_size)
        self.lr = 0.01
    
    def relu(self, x):
        return np.maximum(0, x)
    
    def relu_deriv(self, x):
        return (x > 0).astype(float)
    
    def forward(self, x):
        x = x.flatten()
        self.z1 = x @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.relu(self.z2)
        self.z3 = self.a2 @ self.W3 + self.b3
        return float(self.z3[0])
    
    def backward(self, x, y_true):
        x = x.flatten()
        y_true = float(np.ravel(y_true)[0])
        
        # Output gradient
        dz3 = np.array([self.z3[0] - y_true])
        
        # Layer 3
        dW3 = self.a2.reshape(-1, 1) @ dz3.reshape(1, -1)
        db3 = dz3.flatten()
        
        # Layer 2
        da2 = (self.W3 @ dz3).flatten()
        dz2 = da2 * self.relu_deriv(self.z2)
        dW2 = self.a1.reshape(-1, 1) @ dz2.reshape(1, -1)
        db2 = dz2.flatten()
        
        # Layer 1
        da1 = (self.W2 @ dz2).flatten()
        dz1 = da1 * self.relu_deriv(self.z1)
        dW1 = x.reshape(-1, 1) @ dz1.reshape(1, -1)
        db1 = dz1.flatten()
        
        # Update
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
    
    def train(self, X, y, epochs=100):
        losses = []
        for epoch in range(epochs):
            total_loss = 0
            for i in range(len(X)):
                pred = self.forward(X[i])
                loss = (pred - float(np.ravel(y[i])[0])) ** 2
                total_loss += loss
                self.backward(X[i], y[i])
            losses.append(total_loss / len(X))
        return losses
    
    def predict(self, x):
        return self.forward(x)


class NeuralGravityEstimator(Node):
    def __init__(self):
        super().__init__('neural_gravity_estimator')
        
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_callback, 10)
        self.mass_pub = self.create_publisher(Float64, '/estimated_payload_mass', 10)
        
        self.joint_names = [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
        ]
        
        self.mlp = TinyMLP(input_size=15)
        self.is_trained = False
        self.current_q = np.zeros(6)
        self.current_qd = np.zeros(6)
        
        self.get_logger().info('Neural Gravity Estimator initialized')
        self.train_synthetic()
        self.timer = self.create_timer(1.0, self.estimate_loop)
    
    def joint_callback(self, msg):
        try:
            self.current_q = np.array([
                msg.position[msg.name.index(name)]
                for name in self.joint_names
            ])
            self.current_qd = np.array([
                msg.velocity[msg.name.index(name)] if msg.velocity else 0.0
                for name in self.joint_names
            ])
        except ValueError:
            pass
    
    def train_synthetic(self):
        self.get_logger().info('Generating 200 synthetic samples...')
        X, y = [], []
        for _ in range(200):
            q = np.random.uniform(-np.pi/2, np.pi/2, 6)
            qd = np.random.uniform(-0.5, 0.5, 6)
            mass = np.random.uniform(0.0, 3.0)
            
            residual = np.array([
                0,
                mass * 9.81 * 0.3 * np.sin(q[1]),
                mass * 9.81 * 0.2 * np.sin(q[1] + q[2]),
                0, 0, 0
            ])
            
            features = np.concatenate([q, qd, residual[:3]])
            X.append(features)
            y.append([mass])
        
        X, y = np.array(X), np.array(y)
        losses = self.mlp.train(X, y, epochs=100)
        self.get_logger().info(f'Training complete! Final MSE: {losses[-1]:.6f}')
        self.is_trained = True
        
        # Validation
        test_features = np.concatenate([np.zeros(6), np.zeros(6), 
                                       np.array([0, 2.0*9.81*0.3, 2.0*9.81*0.2])])
        pred = self.mlp.predict(test_features)
        self.get_logger().info(f'Validation: true=2.0kg, predicted={pred:.3f}kg')
    
    def estimate_loop(self):
        if not self.is_trained:
            return
        
        residual = np.array([
            0,
            0.5 * np.sin(self.current_q[1]),
            0.3 * np.sin(self.current_q[1] + self.current_q[2]),
            0, 0, 0
        ])
        
        features = np.concatenate([self.current_q, self.current_qd, residual[:3]])
        mass_est = self.mlp.predict(features)
        mass_est = np.clip(mass_est, 0.0, 5.0)
        
        msg = Float64()
        msg.data = float(mass_est)
        self.mass_pub.publish(msg)
        self.get_logger().info(f'Estimated payload mass: {mass_est:.3f} kg')


def main(args=None):
    rclpy.init(args=args)
    node = NeuralGravityEstimator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
