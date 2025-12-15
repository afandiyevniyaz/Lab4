close all
clear all
clc

%% Read the image with hand-written characters and extract features
pavadinimas = 'train.png';
pozymiai_tinklo_mokymui = pozymiai_raidems_atpazinti(pavadinimas, 5); 

%% Development of Character Recognizer
P_all = cell2mat(pozymiai_tinklo_mokymui); 

% * DYNAMIC SIZE ADAPTATION *
num_classes = 11; % 1, 2, 3, 4, 5, 6, 7, 8, 9, N, A 

% 1. Calculate number of symbols to use for training
samples_for_T = floor(size(P_all, 2) / num_classes) * num_classes; 

% 2. Cut P matrix to training size
P = P_all(:, 1:samples_for_T); 

% 3. Create T matrix with exact size
T = repmat(eye(num_classes), 1, samples_for_T / num_classes); 

% RBF network trained with 11 neurons
tinklas = newrb(P,T,0,1,11); 

%% Test of the network (recognizer) on the training set
start_test_index = samples_for_T + 1;
end_test_index = min(samples_for_T + num_classes, size(P_all, 2)); 
P2 = P_all(:, start_test_index : end_test_index);

Y2 = sim(tinklas, P2);
[a2, b2] = max(Y2); 

%% Visualize result for training test
raidziu_sk = size(P2,2);
atsakymas = ''; 
for k = 1:raidziu_sk
    switch b2(k)
        case 1
            atsakymas = [atsakymas, '1'];
        case 2
            atsakymas = [atsakymas, '2'];
        case 3
            atsakymas = [atsakymas, '3'];
        case 4
            atsakymas = [atsakymas, '4'];
        case 5
            atsakymas = [atsakymas, '5'];
        case 6
            atsakymas = [atsakymas, '6'];
        case 7
            atsakymas = [atsakymas, '7'];
        case 8
            atsakymas = [atsakymas, '8'];
        case 9
            atsakymas = [atsakymas, '9'];
        case 10
            atsakymas = [atsakymas, 'N'];
        case 11
            atsakymas = [atsakymas, 'A'];
    end
end
disp(['Training Test (11 neurons): ', atsakymas])
figure(7), text(0.1,0.5,atsakymas,'FontSize',38)

%% Extract features of the test image
pavadinimas = 'test.png';
pozymiai_patikrai = pozymiai_raidems_atpazinti(pavadinimas, 1);

%% Character recognition
P2 = cell2mat(pozymiai_patikrai);
Y2 = sim(tinklas, P2);
[a2, b2] = max(Y2);

%% Visualization of result
raidziu_sk = size(P2,2);
atsakymas = ''; 
for k = 1:raidziu_sk
    switch b2(k)
        case 1
            atsakymas = [atsakymas, '1'];
        case 2
            atsakymas = [atsakymas, '2'];
        case 3
            atsakymas = [atsakymas, '3'];
        case 4
            atsakymas = [atsakymas, '4'];
        case 5
            atsakymas = [atsakymas, '5'];
        case 6
            atsakymas = [atsakymas, '6'];
        case 7
            atsakymas = [atsakymas, '7'];
        case 8
            atsakymas = [atsakymas, '8'];
        case 9
            atsakymas = [atsakymas, '9'];
        case 10
            atsakymas = [atsakymas, 'N'];
        case 11
            atsakymas = [atsakymas, 'A'];
    end
end
disp(['Test Result (11 neurons): ', atsakymas]);
figure(8), text(0.1,0.5,atsakymas,'FontSize',38), axis off
