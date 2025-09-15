from __future__ import print_function, division
import time
import os
import copy
import torch
import torch.nn as nn


def train_model(model, criterion, optimizer, scheduler, dataloaders, dataset_sizes, device,
                model_save_path, model_name, num_epochs=25, val_every_n_batches=5):

    since = time.time()


    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    final_model_save_path = os.path.join(model_save_path, f"{model_name}_best.pth")
    os.makedirs(os.path.dirname(final_model_save_path), exist_ok=True)
    all_batch_losses = []    #
    all_batch_accuracies = []#
    batch_info = []          #
    val_losses = []          #
    val_accuracies = []      #
    val_iterations = []      #
    total_batches_processed = 0  #
    epoch_runtimes = []  #

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch}/{num_epochs - 1}')
        print('-' * 50)

        epoch_start_time = time.perf_counter()

        model.train()
        running_loss = 0.0
        running_corrects = 0
        epoch_batch_idx = 0
        train_iterator = iter(dataloaders['train'])

        try:
            while True:
                epoch_batch_idx += 1
                total_batches_processed += 1

                inputs, labels = next(train_iterator)
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                with torch.set_grad_enabled(True):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    loss.backward()
                    optimizer.step()

                batch_loss = loss.item()
                batch_acc = torch.sum(preds == labels.data).double() / inputs.size(0)

                running_loss += batch_loss * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                if epoch_batch_idx % val_every_n_batches == 0:
                    all_batch_losses.append(batch_loss)
                    all_batch_accuracies.append(batch_acc.item())
                    batch_info.append(f"epoch_{epoch}_batch_{epoch_batch_idx}")
                    #
                    print(f'[Train] Epoch {epoch:2d} | Batch {epoch_batch_idx:3d} | '
                          f'Loss: {batch_loss:.4f} | Acc: {batch_acc:.4f}')

                    #
                    model.eval()  #
                    val_running_loss = 0.0
                    val_running_corrects = 0

                    with torch.no_grad():  #
                        for val_inputs, val_labels in dataloaders['val']:
                            val_inputs = val_inputs.to(device)
                            val_labels = val_labels.to(device)

                            val_outputs = model(val_inputs)
                            _, val_preds = torch.max(val_outputs, 1)
                            val_loss = criterion(val_outputs, val_labels)

                            val_running_loss += val_loss.item() * val_inputs.size(0)
                            val_running_corrects += torch.sum(val_preds == val_labels.data)

                    val_epoch_loss = val_running_loss / dataset_sizes['val']
                    val_epoch_acc = val_running_corrects.double() / dataset_sizes['val']

                    val_losses.append(val_epoch_loss)
                    val_accuracies.append(val_epoch_acc.item())
                    val_iterations.append(total_batches_processed)

                    print(f'[Val] Loss: {val_epoch_loss:.4f} | Acc: {val_epoch_acc:.4f}')

                    if val_epoch_acc > best_acc:
                        best_acc = val_epoch_acc
                        best_model_wts = copy.deepcopy(model.state_dict())
                        torch.save(best_model_wts, final_model_save_path)

                    model.train()

        except StopIteration:
            print(f'\n[Train] Epoch {epoch} training data processing has been completed（ {epoch_batch_idx} batch）')

        epoch_end_time = time.perf_counter()
        epoch_runtime = round(epoch_end_time - epoch_start_time, 2)
        epoch_runtimes.append(epoch_runtime)
        print(f'[Epoch Runtime] Epoch {epoch:2d} rutime: {epoch_runtime} s')
        #
        epoch_loss = running_loss / dataset_sizes['train']  #
        epoch_acc = running_corrects.double() / dataset_sizes['train']  #
        print(f'\n[Epoch Summary] Epoch {epoch:2d} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f}')

        scheduler.step()

    time_elapsed = time.time() - since
    print(f'\n{"="*50}')
    print(f'Training Complete! | Time: {time_elapsed//60:.0f}m {time_elapsed%60:.0f}s')
    print(f'Best Validation Accuracy: {best_acc:.4f}')
    print(f'Best Model Path: {final_model_save_path}')

    result_dir = os.path.join(f'result/runtime/12/{model_name}')
    epoch_runtime_path = os.path.join(result_dir, 'epoch_runtimes.csv')
    with open(epoch_runtime_path, 'w', encoding='utf-8') as f:
        f.write("epoch, runtime_seconds\n")
        for i, runtime in enumerate(epoch_runtimes):
            f.write(f"{i},{runtime:.2f}\n")
    print(f'Epoch runtime is saved to：{epoch_runtime_path}')


    model.load_state_dict(best_model_wts)
    return model