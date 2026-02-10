import os
import torch
import time

class Trainer:
    """Orchestrates model training,validation and checkpointing.

    Args:
        model (torch.nn.Module): model to be trained
        criterion (torch.nn.Module): loss function to be used for training
        optimizer (torch.optim.Optimizer): optimizer to be used for training
        device (torch.device): device to be used for training
        save_dir (str): directory to save model

    Attributes:
        model (torch.nn.Module): model to be trained
        device (torch.device): device to be used for training
        save_dir (str): directory to save model
        optimizer (torch.optim.Optimizer): optimizer to be used for training
        criterion (torch.nn.Module): loss function to be used for training
        history (dict): history of training model
            (contains keys: `train_loss`, `train_acc`, `val_loss`, `val_acc`)
        best_loss (float): best loss value
        train_time (float): training time

    Example:
        trainer = Trainer(model=model, optimizer=optimizer, criterion=criterion, device=device)
        history, train_time = trainer.fit(train_loader, val_loader, epochs=10, model_name='best_model')
    """
    def __init__(self, model, criterion, optimizer, device, save_dir="./weights"):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }
        self.best_loss = float("inf")
        self.train_time = 0

    def _run_epoch(self, loader,is_train=True):
        self.model.train() if is_train else self.model.eval()

        running_loss = 0.0
        running_corrects = 0

        with torch.set_grad_enabled(is_train):

            for data,target in loader:
                data, target = data.to(self.device), target.to(self.device)

                if is_train:
                    self.optimizer.zero_grad()

                output = self.model(data)
                loss = self.criterion(output, target)

                if is_train:
                    loss.backward()
                    self.optimizer.step()

                running_loss += loss.item()
                running_corrects += (output.argmax(dim=1) == target).sum().item()

        epoch_loss = running_loss / len(loader)
        epoch_acc = running_corrects / len(loader.dataset)
        return epoch_loss, epoch_acc

    def fit(self,train_loader,val_loader,epochs=10,model_name='best_model'):
        """Train the model
        Args:
            train_loader (torch.utils.data.DataLoader): training data
            val_loader (torch.utils.data.DataLoader): validation data
            epochs (int): number of epochs
            model_name (str): model name for saving best weights

        Returns:
            history (dict): history of training model
                (contains keys: `train_loss`, `train_acc`, `val_loss`, `val_acc`)
            time (float): training time
        """
        print(f"Start training on {self.device}..")

        start_global_time = time.time()
        for epoch in range(epochs):

            epoch_start_time = time.time()
            train_loss, train_acc = self._run_epoch(train_loader,True)
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)

            val_loss, val_acc = self._run_epoch(val_loader,False)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            epoch_duration = time.time() - epoch_start_time

            print(f"Epoch {epoch+1}/{epochs}|"
                  f"Time: {epoch_duration:.1f} sec"
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}|" 
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

            if val_loss < self.best_loss:
                self.best_loss = val_loss
                save_path = os.path.join(self.save_dir,model_name+'.pth')
                torch.save(self.model.state_dict(), save_path)
                print(f" --> model saved to {save_path}")

        self.train_time = time.time() - start_global_time
        print(f"Finished training.. Time: {self.train_time:.1f} sec")
        return self.history, self.train_time
