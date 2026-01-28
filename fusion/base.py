class BaseFusion:
    def __init__(self, models, device):
        self.models = models
        self.device = device
    
    def get_aggregated_grad(self, x, y, attack_instance):
        """
        x: 입력 이미지
        y: 정답 라벨
        attack_instance: get_grad 함수를 호출하기 위한 Attack 객체 (DI Transform 등을 사용하기 위해)
        """
        raise NotImplementedError