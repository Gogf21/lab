

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime

# Создаем папку для сохранения результатов
results_dir = f"lab2_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(results_dir, exist_ok=True)
print(f"Результаты будут сохранены в папку: {results_dir}")

# Функция для сохранения графиков
def save_figure(name, dpi=150):
    plt.savefig(f"{results_dir}/{name}.png", dpi=dpi, bbox_inches='tight')
    print(f"Сохранен график: {name}.png")

# Проверка устройства
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {device}")
print("="*60)

# ======================== 1. ПОДГОТОВКА ДАННЫХ ========================

# Преобразование: тензор + нормализация [0,1]
transform = transforms.Compose([
    transforms.ToTensor()
])

print("Загрузка датасета MNIST...")
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"Обучающая выборка: {len(train_dataset)} изображений")
print(f"Тестовая выборка: {len(test_dataset)} изображений")
print("="*60)

# Визуализация первых 5 элементов обучающей выборки
def visualize_samples(dataset, num_samples=5):
    fig, axes = plt.subplots(1, num_samples, figsize=(10, 2))
    for i in range(num_samples):
        img, label = dataset[i]
        axes[i].imshow(img.squeeze(), cmap='gray')
        axes[i].set_title(f'Класс: {label}', fontsize=10)
        axes[i].axis('off')
    plt.suptitle('Примеры изображений из обучающей выборки MNIST', fontsize=12)
    plt.tight_layout()
    save_figure("1_samples")
    plt.show()

visualize_samples(train_dataset, 5)

# ======================== 2. БАЗОВАЯ МОДЕЛЬ (LeNet-5) ========================

class LeNet5(nn.Module):
    """Классическая архитектура LeNet-5 для MNIST"""
    def __init__(self):
        super(LeNet5, self).__init__()
        # Экстрактор признаков
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # Классификатор
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ======================== МОДИФИЦИРОВАННАЯ МОДЕЛЬ ========================

class ModifiedCNN(nn.Module):
    """Модифицированная архитектура с BatchNorm, Dropout и увеличенной шириной"""
    def __init__(self):
        super(ModifiedCNN, self).__init__()
        self.features = nn.Sequential(
            # Блок 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Блок 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Блок 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ======================== ФУНКЦИЯ ОБУЧЕНИЯ ========================

def train_model(model, train_loader, epochs=10, lr=0.001, model_name="Модель"):
    """Обучение модели с логированием результатов"""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    epoch_accuracies = []
    
    print(f"\nОбучение {model_name}...")
    print("-"*50)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if (batch_idx + 1) % 100 == 0:
                print(f"  Эпоха [{epoch+1}/{epochs}], Батч [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100.0 * correct / total
        train_losses.append(epoch_loss)
        epoch_accuracies.append(epoch_acc)
        print(f"  Эпоха [{epoch+1}/{epochs}] завершена, Потери: {epoch_loss:.4f}, Точность: {epoch_acc:.2f}%")
    
    print(f"Обучение {model_name} завершено!")
    return train_losses, epoch_accuracies

# ======================== ФУНКЦИЯ ОЦЕНКИ ========================

def evaluate_model(model, test_loader, model_name="Модель"):
    """Оценка точности модели на тестовой выборке"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100.0 * correct / total
    print(f"{model_name} - Точность на тестовой выборке: {accuracy:.2f}%")
    return accuracy

# ======================== ПОДСЧЕТ ПАРАМЕТРОВ ========================

def count_parameters(model):
    """Подсчет количества обучаемых параметров модели"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ======================== ШУМОВОЙ ТЕСТ ========================

def add_gaussian_noise(image, sigma):
    """Добавление гауссовского шума к изображению"""
    noise = torch.randn_like(image) * sigma
    noisy = image + noise
    return torch.clamp(noisy, 0.0, 1.0)

def noise_robustness_test(model, test_dataset, sigmas=[0.1, 0.2, 0.3, 0.5], model_name="Модель"):
    """Тестирование устойчивости к шуму с визуализацией результатов"""
    model.eval()
    fig, axes = plt.subplots(10, len(sigmas)+1, figsize=(14, 12))
    
    print(f"\nТестирование устойчивости к шуму ({model_name})...")
    
    for digit in range(10):
        idx = None
        for i, (_, label) in enumerate(test_dataset):
            if label == digit:
                idx = i
                break
        
        if idx is None:
            continue
        
        original_img, _ = test_dataset[idx]
        original_img = original_img.unsqueeze(0).to(device)
        
        # Оригинал
        axes[digit, 0].imshow(original_img.cpu().squeeze(), cmap='gray')
        axes[digit, 0].set_title(f'Эталон: {digit}', fontsize=9)
        axes[digit, 0].axis('off')
        
        # Для каждого уровня шума
        for j, sigma in enumerate(sigmas):
            noisy_img = add_gaussian_noise(original_img, sigma)
            with torch.no_grad():
                output = model(noisy_img)
                pred = torch.argmax(output, dim=1).item()
            
            axes[digit, j+1].imshow(noisy_img.cpu().squeeze(), cmap='gray')
            axes[digit, j+1].set_title(f'σ={sigma}\n{pred}', fontsize=9)
            axes[digit, j+1].axis('off')
    
    plt.suptitle(f'Устойчивость к гауссовскому шуму ({model_name})', fontsize=14)
    plt.tight_layout()
    save_figure(f"2_noise_test_{model_name}")
    plt.show()

def evaluate_noisy(model, test_loader, sigma):
    """Оценка точности модели на зашумленной тестовой выборке"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = add_gaussian_noise(images, sigma).to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total

# ======================== ВИЗУАЛИЗАЦИЯ КАРТ ПРИЗНАКОВ ========================

def visualize_feature_maps(model, test_dataset, model_name="Модель"):
    """Визуализация карт признаков первого сверточного слоя"""
    img, label = test_dataset[0]
    img_batch = img.unsqueeze(0).to(device)
    
    activation = {}
    def hook_fn(m, i, o):
        activation['features'] = o.detach()
    
    handle = model.features[0].register_forward_hook(hook_fn)
    
    model.eval()
    with torch.no_grad():
        _ = model(img_batch)
    
    handle.remove()
    
    fmaps = activation['features'].squeeze(0).cpu()
    num_filters = fmaps.shape[0]
    cols = 3
    rows = (num_filters + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2*rows))
    axes = axes.flatten() if rows > 1 else [axes]
    
    for i in range(num_filters):
        axes[i].imshow(fmaps[i], cmap='gray')
        axes[i].set_title(f'Фильтр {i+1}', fontsize=9)
        axes[i].axis('off')
    
    for i in range(num_filters, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f'Карты признаков первого сверточного слоя ({model_name})\nИсходная цифра: {label}', fontsize=12)
    plt.tight_layout()
    save_figure(f"3_feature_maps_{model_name}")
    plt.show()

# ======================== ГЛАВНАЯ ФУНКЦИЯ ========================

def main():
    print("\n" + "="*60)
    print("НАЧАЛО ЛАБОРАТОРНОЙ РАБОТЫ №2")
    print("Сверточные нейронные сети для классификации изображений")
    print("="*60)
    
    # Сохраняем информацию о запуске
    with open(f"{results_dir}/info.txt", "w", encoding="utf-8") as f:
        f.write(f"Лабораторная работа №2\n")
        f.write(f"Дата и время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Устройство: {device}\n")
        f.write(f"Batch size: {batch_size}\n\n")
    
    # ========== ЗАДАЧА 1: БАЗОВАЯ МОДЕЛЬ LeNet-5 ==========
    print("\n" + "▀"*60)
    print("ЗАДАЧА 1: РАЗРАБОТКА И ИССЛЕДОВАНИЕ LeNet-5")
    print("▀"*60)
    
    model_lenet = LeNet5()
    print(f"\nАрхитектура LeNet-5:")
    print(model_lenet)
    print(f"\nКоличество обучаемых параметров: {count_parameters(model_lenet):,}")
    
    # Сохраняем архитектуру
    with open(f"{results_dir}/info.txt", "a", encoding="utf-8") as f:
        f.write(f"\nLeNet-5 параметров: {count_parameters(model_lenet):,}\n")
    
    # Обучение LeNet-5
    losses_lenet, acc_lenet = train_model(model_lenet, train_loader, epochs=10, model_name="LeNet-5")
    
    # График потерь и точности LeNet-5
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(losses_lenet, 'b-', linewidth=2)
    ax1.set_title('Функция потерь LeNet-5')
    ax1.set_xlabel('Эпоха')
    ax1.set_ylabel('Потери')
    ax1.grid(True)
    
    ax2.plot(acc_lenet, 'r-', linewidth=2)
    ax2.set_title('Точность обучения LeNet-5')
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('Точность (%)')
    ax2.grid(True)
    plt.tight_layout()
    save_figure("4_lenet5_loss_accuracy")
    plt.show()
    
    # Оценка на тесте
    test_acc_lenet = evaluate_model(model_lenet, test_loader, "LeNet-5")
    
    # Визуализация карт признаков
    visualize_feature_maps(model_lenet, test_dataset, "LeNet-5")
    
    # Тест на устойчивость к шуму
    noise_robustness_test(model_lenet, test_dataset, [0.1, 0.2, 0.3, 0.5], "LeNet-5")
    
    # ========== ЗАДАЧА 2: МОДИФИЦИРОВАННАЯ МОДЕЛЬ ==========
    print("\n" + "▀"*60)
    print("ЗАДАЧА 2: МОДИФИЦИРОВАННАЯ АРХИТЕКТУРА CNN")
    print("▀"*60)
    
    model_modified = ModifiedCNN()
    print(f"\nАрхитектура ModifiedCNN:")
    print(model_modified)
    print(f"\nКоличество обучаемых параметров: {count_parameters(model_modified):,}")
    
    with open(f"{results_dir}/info.txt", "a", encoding="utf-8") as f:
        f.write(f"ModifiedCNN параметров: {count_parameters(model_modified):,}\n")
    
    # Обучение модифицированной модели
    losses_mod, acc_mod = train_model(model_modified, train_loader, epochs=10, model_name="ModifiedCNN")
    
    # График потерь и точности ModifiedCNN
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(losses_mod, 'b-', linewidth=2)
    ax1.set_title('Функция потерь ModifiedCNN')
    ax1.set_xlabel('Эпоха')
    ax1.set_ylabel('Потери')
    ax1.grid(True)
    
    ax2.plot(acc_mod, 'r-', linewidth=2)
    ax2.set_title('Точность обучения ModifiedCNN')
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('Точность (%)')
    ax2.grid(True)
    plt.tight_layout()
    save_figure("5_modified_loss_accuracy")
    plt.show()
    
    # Оценка на тесте
    test_acc_modified = evaluate_model(model_modified, test_loader, "ModifiedCNN")
    
    # Визуализация карт признаков
    visualize_feature_maps(model_modified, test_dataset, "ModifiedCNN")
    
    # Тест на устойчивость к шуму
    noise_robustness_test(model_modified, test_dataset, [0.1, 0.2, 0.3, 0.5], "ModifiedCNN")
    
    # ========== СРАВНЕНИЕ МОДЕЛЕЙ ==========
    print("\n" + "="*60)
    print("СРАВНИТЕЛЬНЫЙ АНАЛИЗ МОДЕЛЕЙ")
    print("="*60)
    
    epoch_lenet_95 = next((i+1 for i, acc in enumerate(acc_lenet) if acc >= 95), len(acc_lenet))
    epoch_mod_95 = next((i+1 for i, acc in enumerate(acc_mod) if acc >= 95), len(acc_mod))
    
    # Тест на шум с разными sigma
    sigma_values = [0.1, 0.2, 0.3, 0.5]
    noisy_acc_lenet = []
    noisy_acc_modified = []
    
    print("\nОценка устойчивости к шуму на всей тестовой выборке:")
    print("-"*60)
    for sigma in sigma_values:
        acc_lenet_noisy = evaluate_noisy(model_lenet, test_loader, sigma)
        acc_modified_noisy = evaluate_noisy(model_modified, test_loader, sigma)
        noisy_acc_lenet.append(acc_lenet_noisy)
        noisy_acc_modified.append(acc_modified_noisy)
        print(f"σ = {sigma}: LeNet-5 = {acc_lenet_noisy:.2f}% | ModifiedCNN = {acc_modified_noisy:.2f}%")
    
    # График устойчивости к шуму
    plt.figure(figsize=(10, 6))
    plt.plot(sigma_values, noisy_acc_lenet, 'b-o', label='LeNet-5', linewidth=2, markersize=8)
    plt.plot(sigma_values, noisy_acc_modified, 'r-s', label='ModifiedCNN', linewidth=2, markersize=8)
    plt.xlabel('Уровень шума (σ)', fontsize=12)
    plt.ylabel('Точность (%)', fontsize=12)
    plt.title('Сравнение устойчивости к гауссовскому шуму', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    save_figure("6_noise_comparison")
    plt.show()
    
    # Сравнение графиков обучения
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(losses_lenet, 'b-', label='LeNet-5', linewidth=2)
    ax1.plot(losses_mod, 'r-', label='ModifiedCNN', linewidth=2)
    ax1.set_title('Сравнение функции потерь', fontsize=12)
    ax1.set_xlabel('Эпоха')
    ax1.set_ylabel('Потери')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(acc_lenet, 'b-', label='LeNet-5', linewidth=2)
    ax2.plot(acc_mod, 'r-', label='ModifiedCNN', linewidth=2)
    ax2.set_title('Сравнение точности обучения', fontsize=12)
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('Точность (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    save_figure("7_training_comparison")
    plt.show()
    
    # Итоговая таблица
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = [
        ['Параметр', 'LeNet-5', 'ModifiedCNN'],
        ['Точность на тесте (%)', f'{test_acc_lenet:.2f}', f'{test_acc_modified:.2f}'],
        ['Количество параметров', f'{count_parameters(model_lenet):,}', f'{count_parameters(model_modified):,}'],
        ['Эпох до 95% точности', epoch_lenet_95, epoch_mod_95],
        [f'Точность при σ={sigma_values[2]} (%)', f'{noisy_acc_lenet[2]:.2f}', f'{noisy_acc_modified[2]:.2f}']
    ]
    
    table = ax.table(cellText=table_data, loc='center', cellLoc='center', colWidths=[0.35, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.5)
    
    # Цвета
    for i in range(3):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    for i in range(1, 5):
        table[(i, 0)].set_facecolor('#e8f4f8')
    
    plt.title('Сравнительная таблица результатов', fontsize=14, pad=20)
    save_figure("8_comparison_table")
    plt.show()
    
    # Сохраняем все результаты в текстовый файл
    with open(f"{results_dir}/results.txt", "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("РЕЗУЛЬТАТЫ ЛАБОРАТОРНОЙ РАБОТЫ №2\n")
        f.write("="*60 + "\n\n")
        
        f.write("LeNet-5:\n")
        f.write(f"  Точность на тесте: {test_acc_lenet:.2f}%\n")
        f.write(f"  Параметров: {count_parameters(model_lenet):,}\n")
        f.write(f"  Эпох до 95%: {epoch_lenet_95}\n\n")
        
        f.write("ModifiedCNN:\n")
        f.write(f"  Точность на тесте: {test_acc_modified:.2f}%\n")
        f.write(f"  Параметров: {count_parameters(model_modified):,}\n")
        f.write(f"  Эпох до 95%: {epoch_mod_95}\n\n")
        
        f.write("Устойчивость к шуму:\n")
        f.write(f"{'σ':<10} {'LeNet-5 (%)':<15} {'ModifiedCNN (%)':<15}\n")
        f.write("-"*40 + "\n")
        for sigma, acc_l, acc_m in zip(sigma_values, noisy_acc_lenet, noisy_acc_modified):
            f.write(f"{sigma:<10} {acc_l:<15.2f} {acc_m:<15.2f}\n")
    
    # Вывод в консоль
    print("\n" + "="*60)
    print("ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ")
    print("="*60)
    print(f"{'Параметр':<35} {'LeNet-5':<20} {'ModifiedCNN':<20}")
    print("-"*75)
    print(f"{'Точность на тестовой выборке (%)':<35} {test_acc_lenet:<20.2f} {test_acc_modified:<20.2f}")
    print(f"{'Количество обучаемых параметров':<35} {count_parameters(model_lenet):<20,} {count_parameters(model_modified):<20,}")
    print(f"{'Эпох до достижения 95% точности':<35} {epoch_lenet_95:<20} {epoch_mod_95:<20}")
    
    print("\n" + "="*60)
    print("ВЫВОДЫ:")
    print("="*60)
    if test_acc_modified > test_acc_lenet:
        print(f"✓ Модифицированная модель показывает более высокую точность (+{test_acc_modified - test_acc_lenet:.2f}%)")
    else:
        print(f"✗ Модифицированная модель показывает более низкую точность")
    
    if epoch_mod_95 < epoch_lenet_95:
        print(f"✓ Модифицированная модель сходится быстрее (на {epoch_lenet_95 - epoch_mod_95} эпоху(и) раньше)")
    else:
        print(f"✗ Модифицированная модель сходится медленнее")
    
    print(f"✓ LeNet-5 имеет значительно меньше параметров: {count_parameters(model_lenet):,} против {count_parameters(model_modified):,}")
    
    print("\n" + "="*60)
    print(f"Лабораторная работа №2 успешно выполнена!")
    print(f"Все результаты сохранены в папку: {results_dir}")
    print("Сохраненные файлы:")
    for f in os.listdir(results_dir):
        print(f"  - {f}")
    print("="*60)

# ======================== ЗАПУСК ПРОГРАММЫ ========================

if __name__ == "__main__":
    main()